import os

import numpy as np
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer

DATASET_NAME = "roneneldan/TinyStories"
TOKENIZER_NAME = "gpt2"

OUTPUT_DIR = "./data"
OUTPUT_FILE = "tinystories_gpt2_raw.bin"
MAX_SAMPLES = 200000
SEQ_LENGTH = 1024
DTYPE = np.uint32


print("=" * 60)
print("TinyStories + GPT2 Raw Binary 生成脚本")
print("=" * 60)

os.makedirs(OUTPUT_DIR, exist_ok=True)
output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)

print(f"\n📥 加载 Tokenizer: {TOKENIZER_NAME}")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print(f"✅ Vocab Size: {tokenizer.vocab_size}")

print(f"\n📚 加载数据集: {DATASET_NAME}")
try:
    dataset = load_dataset(DATASET_NAME, split="train", streaming=False)
    if MAX_SAMPLES and len(dataset) > MAX_SAMPLES:
        dataset = dataset.select(range(MAX_SAMPLES))
    print(f"✅ 样本数: {len(dataset):,}")
except Exception as e:
    print(f"❌ 加载失败: {e}")
    exit()


all_tokens = []


def process_batch(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=SEQ_LENGTH,
        return_attention_mask=False,
    )["input_ids"]


print("\n⚙️  开始处理...")
batch_size = 1000
dataset_list = list(dataset)

for i in tqdm(range(0, len(dataset_list), batch_size)):
    batch = dataset_list[i : i + batch_size]
    batch_dict = {"text": [x["text"] for x in batch]}

    encoded_ids = process_batch(batch_dict)

    for ids in encoded_ids:
        if len(ids) > 0:
            ids.append(tokenizer.eos_token_id)
            all_tokens.extend(ids)

print(f"\n💾 正在写入 Raw Binary: {output_path}")

total_tokens = len(all_tokens)
fp = np.memmap(output_path, dtype=DTYPE, mode="w+", shape=(total_tokens,))

fp[:] = all_tokens[:]

fp.flush()

del fp

print(f"✅ 保存完成！")
print(f"  - 总 Token: {total_tokens:,}")
print(f"  - 数据类型: {DTYPE.__name__}")
print(f"  - 文件大小: {os.path.getsize(output_path) / 1024**2:.2f} MB")


print("\n🔍 验证读取（模拟 MMapDataset）...")
check_data = np.memmap(output_path, dtype=DTYPE, mode="r")

print(f"  - 读取形状: {check_data.shape}")
print(f"  - 前10个ID: {check_data[:10]}")
print(f"  - 解码预览: {tokenizer.decode(check_data[:50])}")

print("\n" + "=" * 60)
print("请在 train.py 中设置：")
print(f"DATA_PATH = '{output_path}'")
print(f"TOKENIZER_NAME = '{TOKENIZER_NAME}'")
print(f"dataset = MMapDataset(..., dtype=np.{DTYPE.__name__})")  # 重要！
print("=" * 60)
