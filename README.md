# ProtoTron

ProtoTron is a from-scratch implementation of a distributed training system for Large Language Models (LLMs), demonstrating core techniques in **Tensor Parallelism (TP)**, **Sequence Parallelism (SP)**, and **Data Parallelism (DP)**. This project is designed for learning and experimentation, showcasing how modern frameworks like Megatron-LM achieve efficient distributed training.

## 🎯 Project Overview

This implementation focuses on clarity and educational value, providing a readable codebase that demonstrates:
- How to split model parameters and activations across devices (Tensor Parallelism)
- How to reduce activation memory via sequence-level sharding (Sequence Parallelism)
- How to implement custom gradient synchronization for Data Parallelism
- How to build efficient data pipelines using memory-mapped files

## ✨ Core Features

### 1. Distributed Parallelism

**Tensor Parallelism (TP)**
- **Column-Parallel Linear**: Splits weight matrices column-wise across TP ranks, performing distributed `All-Reduce` after computation
- **Row-Parallel Linear**: Splits weight matrices row-wise, requires input gathering or gradient `All-Reduce`
- **Vocab-Parallel Embedding**: Partitions vocabulary embedding table across TP devices to reduce memory footprint
- **Vocab-Parallel Cross-Entropy**: Computes loss directly on sharded logits without gathering full vocabulary distribution

**Sequence Parallelism (SP)**
- Distributes sequence tokens across TP ranks during non-tensor operations (LayerNorm)
- Significantly reduces activation memory for long-sequence training
- Seamlessly integrates with RMSNorm via `All-Gather` / `Reduce-Scatter` ops

**Data Parallelism (DP)**
- Custom `OverlapBucketDDP` implementation with gradient bucketing
- Overlaps gradient synchronization with backward computation for improved throughput
- Supports `no_sync()` context manager for gradient accumulation
- Implements efficient `All-Reduce` communication using bucketed gradients

### 2. Model Architecture

**ProtoDense: A Simplified Decoder-Only Transformer**
- **RoPE (Rotary Positional Embeddings)**: Enables better length extrapolation
- **SwiGLU Activation**: Gated activation function used in modern LLMs (GPT-4, LLaMA)
- **RMSNorm**: Lightweight normalization for stable training
- **GQA (Grouped Query Attention)**: Configurable number of KV heads for memory efficiency
- **Flash Attention**: Currently under development
- **No Dropout**: Follows modern pre-training practices (dropout is typically disabled in large-scale pre-training)

### 3. Mixed Precision Training

**`MixPrecisionOptimizer`**
- Maintains FP32 master weights for numerical stability
- Supports **BFloat16** and **FP32** parameter dtypes
- **Does NOT support FP16** (will raise `TypeError`)
- Handles gradient clipping with correct norm computation across TP ranks
- Automatically manages gradient/parameter dtype conversion

### 4. Efficient Data Pipeline

**Memory-Mapped Dataset (`MMapDataset`)**
- Uses `numpy.memmap` for zero-copy data loading
- Loads multi-GB datasets without consuming RAM
- Supports random access and shuffling for large-scale pre-training
- Compatible with PyTorch `DataLoader` and multi-worker loading

## 📁 Project Structure

```
ProtoTron/
├── scripts/
│   ├── tiny_story.py          # Preprocess TinyStories → binary format
│   ├── train.py               # Main training script (TP + DP)
│   └── inference.py           # Distributed inference with TP
├── src/prototron/
│   ├── core/
│   │   └── mesh.py            # ProtoMesh: Manages TP/DP process groups
│   ├── data/
│   │   └── mmap_dataset.py    # MMapDataset: Memory-mapped data loader
│   ├── data_parallel/
│   │   └── ddp.py             # OverlapBucketDDP: Custom DDP implementation
│   ├── models/
│   │   ├── proto_dense.py     # ProtoDense model
│   │   ├── config.py          # ProtoDenseConfig dataclass
│   │   └── checkpoint_mixin.py # Model checkpointing utilities
│   ├── optimizer/
│   │   └── mix_precision.py   # MixPrecisionOptimizer (FP32/BF16 only)
│   └── tensor_parallel/
│       ├── linear.py          # Column/Row Parallel Linear layers
│       ├── embedding.py       # Vocab Parallel Embedding
│       ├── attention.py       # Parallel Attention with RoPE
│       └── cross_entropy.py   # Vocab Parallel Cross-Entropy Loss
└── tests/                      # Unit tests for TP/SP/DP components
```

## 🚀 Quick Start

### Prerequisites

```bash
uv sync
```

### Step 1: Data Preparation

Generate the TinyStories training data in binary format:

```bash
uv run scripts/tiny_story.py
```

This will:
1. Download the `roneneldan/TinyStories` dataset
2. Tokenize using GPT-2 tokenizer
3. Save as `data/tinystories_gpt2_raw.bin` (memory-mapped binary file)

### Step 2: Training

Configure training hyperparameters in `scripts/train.py`:
- `TP_SIZE`: Tensor Parallel size (default: 2)
- `BATCH_SIZE`: Per-device batch size
- `NUM_STEPS`: Total training micro-steps
- `GRADIENT_ACCUMULATION_STEPS`: Gradient accumulation factor

Run distributed training:

```bash
# 2 GPUs with TP=2
torchrun --nproc_per_node=2 scripts/train.py
```

The script will automatically:
- Initialize TP and DP process groups
- Load data via `MMapDataset`
- Train with mixed precision (BF16)
- Save checkpoints periodically

### Step 3: Inference

Generate text using the trained model:

```bash
torchrun --nproc_per_node=2 scripts/inference.py \
    --checkpoint_dir checkpoints/final_model \
    --prompt "Once upon a time" \
    --max_new_tokens 100 \
    --temperature 0.7
```

The inference script handles:
- Loading TP-sharded model weights
- Gathering logits across TP ranks
- Token sampling and generation

## 🧪 Testing

Run unit tests to verify TP/DP correctness:

```bash
pytest tests/
```

Key tests include:
- `test_shared_optimizer.py`: Validates gradient synchronization across TP ranks
- `test_ddp_mock.py`: Verifies `OverlapBucketDDP` gradient bucketing

## 📚 Technical Highlights

### Custom DDP Implementation
Unlike PyTorch's built-in DDP, `OverlapBucketDDP`:
- Uses **gradient bucketing** to reduce communication overhead
- Overlaps `All-Reduce` with backward pass via async operations
- Supports gradient accumulation via `no_sync()` context manager

### Tensor Parallelism with Sequence Parallelism
- `ParallelAttention` uses `All-Gather` on sequence dimension before attention computation
- `RMSNorm` uses `Reduce-Scatter` to distribute normalized output across TP ranks
- Eliminates redundant activation storage across TP devices

### Vocab-Parallel Loss Computation
- Computes `log_softmax` and `nll_loss` locally on each TP rank
- Only synchronizes scalar loss value via `All-Reduce`
- Avoids expensive full-vocabulary logits gathering

## ⚠️ Important Notes

- **FP16 is NOT supported**: The `MixPrecisionOptimizer` only accepts `torch.float32` or `torch.bfloat16` parameters
- **Sequence Parallelism requires TP > 1**: SP is only activated when `tensor_parallel_size > 1`
- **Data must be preprocessed**: Use `scripts/tony_story.py` to generate compatible binary data

## 🎓 Learning Resources

This project implements techniques from:
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM): Efficient model-parallel training
- [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198): Sequence Parallelism
- [LLaMA](https://arxiv.org/abs/2302.13971): Modern transformer architecture (RMSNorm, SwiGLU, RoPE)

## 🛠 Design Philosophy

- **Clarity over performance**: Code prioritizes readability to make parallel algorithms transparent
- **Minimal dependencies**: Uses only PyTorch and standard libraries for core functionality
- **Modular design**: Each parallelism strategy is implemented as independent, composable components
