import os
import torch
import argparse
import json
import torch.distributed as dist
from dataclasses import asdict
from transformers import AutoTokenizer

from prototron.core.mesh import ProtoMesh
from prototron.models.proto_dense import ProtoDense, ProtoDenseConfig

def get_args():
    parser = argparse.ArgumentParser(description="Inference for ProtoTron")
    parser.add_argument("--checkpoint_dir", type=str, required=True, help="Path to checkpoint directory")
    parser.add_argument("--tokenizer_name", type=str, default="gpt2", help="Tokenizer name")
    parser.add_argument("--prompt", type=str, default="Once upon a time", help="Input prompt")
    parser.add_argument("--max_new_tokens", type=int, default=100, help="Number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (0 for greedy)")
    parser.add_argument("--top_k", type=int, default=50, help="Top-k sampling")
    parser.add_argument("--tp_size", type=int, default=2, help="Tensor Parallel size (must match training)")
    return parser.parse_args()

@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens, device, temperature, top_k, tp_group):
    model.eval()
    rank = dist.get_rank() if dist.is_initialized() else 0
    
    # 编码输入
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    generated = input_ids.clone()

    if rank == 0:
        print(f"\n📝 Prompt: {prompt}")
        print("-" * 40)

    for _ in range(max_new_tokens):
        # 1. 前向传播
        logits_parallel, _ = model(generated)

        # 2. 获取本地最后一位 logits
        last_logits_local = logits_parallel[:, -1, :].contiguous()

        # 3. 聚合 TP 组内的 Logits
        if dist.is_initialized():
            gathered_logits = [torch.zeros_like(last_logits_local) for _ in range(dist.get_world_size(group=tp_group))]
            dist.all_gather(gathered_logits, last_logits_local, group=tp_group)
            full_logits = torch.cat(gathered_logits, dim=-1)
        else:
            full_logits = last_logits_local

        # 4. 采样逻辑 (仅在 Rank 0 执行)
        if rank == 0:
            if temperature == 0:
                # 贪婪搜索
                next_token = torch.argmax(full_logits, dim=-1, keepdim=True)
            else:
                # 温度采样
                next_token_logits = full_logits / temperature
                if top_k > 0:
                    v, _ = torch.topk(next_token_logits, top_k)
                    next_token_logits[next_token_logits < v[:, [-1]]] = -float("Inf")
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = torch.zeros((1, 1), dtype=torch.long, device=device)

        # 5. 同步 Token 到所有卡
        if dist.is_initialized():
            # 这里 src 使用组内的 rank 0，通常对应全局 rank 0
            dist.broadcast(next_token, src=0, group=tp_group)

        # 6. 更新并打印
        generated = torch.cat((generated, next_token), dim=1)
        
        if rank == 0:
            word = tokenizer.decode(next_token[0], skip_special_tokens=True)
            print(word, end="", flush=True)

        if next_token.item() == tokenizer.eos_token_id:
            break

    if rank == 0:
        print("\n" + "-" * 40)
        return tokenizer.decode(generated[0], skip_special_tokens=True)
    return None

def main():
    args = get_args()

    # 1. 环境初始化
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    if not dist.is_initialized():
        dist.init_process_group("nccl")
    
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    # 2. 加载配置
    config_path = os.path.join(args.checkpoint_dir, "config.json")
    with open(config_path, "r") as f:
        config_dict = json.load(f)

    valid_keys = ProtoDenseConfig.__dataclass_fields__.keys()
    filtered_config = {k: v for k, v in config_dict.items() if k in valid_keys}
    
    # 强制覆盖 TP 参数，确保推理环境正确
    filtered_config["tp_size"] = args.tp_size
    if filtered_config.get("params_dtype") in ["torch.bfloat16", "bfloat16"]:
        filtered_config["params_dtype"] = torch.bfloat16
    else:
        filtered_config["params_dtype"] = torch.float32

    config = ProtoDenseConfig(**filtered_config)
    config.sequence_parallel = False
    # 3. 初始化 Mesh 和模型
    mesh = ProtoMesh(
        data_parallel_size=world_size // args.tp_size,
        tensor_parallel_size=args.tp_size,
        device_type="cuda",
    )
    
    model = ProtoDense(config, mesh).to(device)
    
    # 4. 加载权重
    # 此时 model 内部会自动根据 tp_size 进行分片加载
    model.from_pretrained(args.checkpoint_dir)

    # 5. 加载 Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)

    # 6. 执行生成
    generate(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        device=device,
        temperature=args.temperature,
        top_k=args.top_k,
        tp_group=mesh.get_tp_group()
    )

if __name__ == "__main__":
    main()