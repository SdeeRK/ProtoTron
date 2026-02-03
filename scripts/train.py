import math

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    get_constant_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from prototron.core import ProtoMesh
from prototron.data import MMapDataset
from prototron.models import ProtoDense, ProtoDenseConfig
from prototron.optimizer.mix_precision import MixPrecisionOptimizer

TP_SIZE = 2

VOCAB_SIZE_MULTIPLIER = 2
HIDDEN_SIZE = 1024
NUM_LAYERS = 12
NUM_ATTENTION_HEADS = 16
NUM_KEY_VALUE_HEADS = 4
MAX_SEQ_LEN = 1024
INTERMEDIATE_SIZE = 3584

BATCH_SIZE = 16
NUM_STEPS = 50000
WARMUP_STEPS = 50
GRADIENT_ACCUMULATION_STEPS = 8

BASE_LR = 3e-4
EMBEDDING_LR = 1e-4
MAX_GRAD_NORM = 1.0

DATA_PATH = "data/tinystories_gpt2_raw.bin"
TOKENIZER_NAME = "gpt2"
CHECKPOINT_DIR = "./checkpoints/final_model"
MODEL_PATH = None

USE_BF16 = True
LOG_INTERVAL = 1
SAVE_INTERVAL = 1000

mesh = ProtoMesh(tensor_parallel_size=TP_SIZE)
rank = mesh.get_rank()

if rank == 0:
    print(f"🚀 [INIT] TP_SIZE={TP_SIZE}, Device={mesh.device}")

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, trust_remote_code=True)
vocab_size = math.ceil(tokenizer.vocab_size / TP_SIZE) * VOCAB_SIZE_MULTIPLIER

config = ProtoDenseConfig(
    vocab_size=vocab_size,
    hidden_size=HIDDEN_SIZE,
    num_layers=NUM_LAYERS,
    num_attention_heads=NUM_ATTENTION_HEADS,
    num_key_value_heads=NUM_KEY_VALUE_HEADS,
    max_position_embeddings=MAX_SEQ_LEN,
    intermediate_size=INTERMEDIATE_SIZE,
    tp_size=TP_SIZE,
    sequence_parallel=True,
    params_dtype=torch.bfloat16 if USE_BF16 else torch.float32,
)

model = ProtoDense(config, mesh).to(mesh.device)
if MODEL_PATH:
    model.from_pretrained(MODEL_PATH)
    print("加载模型从", MODEL_PATH)

embedding_params = [p for n, p in model.named_parameters() if "embedding" in n]
other_params = [p for n, p in model.named_parameters() if "embedding" not in n]

base_optimizer = AdamW(
    [
        {"params": other_params, "lr": BASE_LR},
        {"params": embedding_params, "lr": EMBEDDING_LR},
    ],
    betas=(0.9, 0.95),
    weight_decay=0.1,
)

num_update_steps = NUM_STEPS // GRADIENT_ACCUMULATION_STEPS

if rank == 0:
    print(f"🔄 总微步数 (Micro Steps): {NUM_STEPS}")
    print(f"🔄 真实更新步数 (Global Steps): {num_update_steps}")

scheduler = get_linear_schedule_with_warmup(
    optimizer=base_optimizer,
    num_warmup_steps=WARMUP_STEPS,
    num_training_steps=NUM_STEPS,
)

optimizer = MixPrecisionOptimizer(base_optimizer, mesh)


dataset = MMapDataset(data_path=DATA_PATH, seq_len=MAX_SEQ_LEN, dtype=np.uint32)
dataloader = DataLoader(
    dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True
)
dataloader_iter = iter(dataloader)


model.train()
optimizer.zero_grad()
total_loss_accum = 0.0
last_grad_norm = 0.0

if rank == 0:
    print("=" * 60)
    print("开始训练...")
    print("=" * 60)

for step in range(1, NUM_STEPS + 1):
    try:
        batch = next(dataloader_iter)
    except StopIteration:
        dataloader_iter = iter(dataloader)
        batch = next(dataloader_iter)

    input_ids = batch["input_ids"].to(mesh.device)
    labels = batch["labels"].to(mesh.device)

    logits, loss_raw = model(input_ids, labels)

    loss = loss_raw / GRADIENT_ACCUMULATION_STEPS

    if torch.isnan(loss):
        raise ValueError(f"Loss became NaN at step {step}")

    loss.backward()

    total_loss_accum += loss_raw.item()

    if step % GRADIENT_ACCUMULATION_STEPS == 0:
        # Update
        last_grad_norm = optimizer.step(max_norm=MAX_GRAD_NORM)
        scheduler.step()
        optimizer.zero_grad()

        global_step = step // GRADIENT_ACCUMULATION_STEPS

        if rank == 0 and global_step % LOG_INTERVAL == 0:
            avg_loss = total_loss_accum / GRADIENT_ACCUMULATION_STEPS
            ppl = math.exp(avg_loss) if avg_loss < 20 else float("inf")
            lrs = scheduler.get_last_lr()

            print(
                f"Update {global_step:4d}/{num_update_steps} | "
                f"Micro Step {step} | "
                f"Loss: {avg_loss:.4f} | "
                f"PPL: {ppl:8.2f} | "
                f"Grad: {last_grad_norm:6.2f} | "
                f"LR: {lrs[0]:.2e}"
            )

        total_loss_accum = 0.0

    if step % SAVE_INTERVAL == 0:
        ckpt_path = f"{CHECKPOINT_DIR}_step_{step}"
        model.save_pretrained(ckpt_path)
        if rank == 0:
            print(f"💾 Checkpoint saved: {ckpt_path}")


model.save_pretrained(CHECKPOINT_DIR)
print("🎉 Training Complete!")
