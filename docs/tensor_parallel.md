## Embedding

模型的 embedding 由于矩阵过大，如果每个卡上都存一个完整的 emebedding 太耗费显存且没有必要。目前的 `qwen3-8b` 模型的参数如下

```json
{
	"vocab_size": 151936,
	"hidden_size": 4096,
}
```

那么根据计算，假设模型是 `bfloat16` 两字节的大小。

$$
\text{embedding-size} = 151936 \times 4096 \times 2 \div 1024 \div 1024 = 1,187 MB
$$

大小为 1 个 G 左右。

### 切分方式

`embedding` 底层矩阵维度是 `vocab_size * hidden_size` 。所以我们对 `vocab_size` 维度进行切分。需要保证的是字典维度必须被整除。

```python
assert self.num_embeddings % self.tp_size == 0, (
	"num embedding must be devided by tp size"
)
```

那么每个 rank 拿到的 embedding 为 `vocab_size / tp_size * hidden_size`。

![Embedding Split](png/Pasted%20image%2020260201123717.png)

### 前向计算和反向传播

![Embedding Forward Backward](png/Pasted%20image%2020260201123946.png)

整体流程上图所示，TP 的输入都是相同的。模型目前所有的并行，不是对模型切分就是对输入切分。TP 是对模型切分，所以他们的输入必须相同。

在前向传播的过程中，我们对输入的 `token id ` 进行判断，如果他在该卡 `tp rank` 的范围内，则进行索引。如果不在，则返回为 0 的 embedding。最终每个卡都拿到了自己部分的 embedding 输出。他们都是不完整的，需要进行相加操作，也就是 `all reduce`，由于不属于自己部分的填充为 0，不仅可以隔绝梯度，同时相加也不影响模型的输出的精度。

在反向传播中，模型的 `grad output` 是相同的，因为模型的输出都是一样的。所以不需要进行任何通信。同时模型的梯度只需要则是空白处为 0，有颜色处为自己原始梯度。Pytorch 会自行跟踪。

```python
    def forward(self, input_: torch.Tensor) -> torch.Tensor:
		input_mask = (input_ < self.vocab_start_index) | (
			input_ >= self.vocab_end_index
		)
		mask_input = input_.clone() - self.vocab_start_index
		mask_input[input_mask] = 0

		output_parallel = F.embedding(mask_input, self.weight)
		output_parallel[input_mask, :] = 0.0

		output = reduce_from_tensor_parallel_region(
			output_parallel, self.tp_group
		)
		return output
```

其中 `reduce_from_tensor_parallel_region` 是对模型结果进行 `all reduce` ，而反向传播则无任何操作。

## RowParallelLinear

`row parallel linear` 是运用了线性代数知识，为了更直观地展示 **RowParallelLinear** 的数学原理，我们可以利用分块矩阵乘法（Block Matrix Multiplication）将原始公式、切分形式及其等价性写在同一个等式链中：

$$
Y = XW = \underbrace{\begin{bmatrix} X_1 & X_2 & \cdots & X_n \end{bmatrix}}_{\text{输入按列切分}} \begin{bmatrix} W_1 \\ W_2 \\ \vdots \\ W_n \end{bmatrix}_{\text{权重按行切分}} = \sum_{i=1}^{n} X_i W_i
$$

### 切分方式

需要对模型的输入进行纵切分，同时对权重进行横切分，具体如图所示。

![Row Parallel Linear Split 1](png/Pasted%20image%2020260201130300.png)

![Row Parallel Linear Split 2](png/Pasted%20image%2020260201130321.png)

### 前向计算和反向传播

首先判断模型的输入和输出。

1. 输入是否一致？不一致，每个 rank 拿到的输入都是切分的一部分。
2. 输出是否一致？一致，模型最后会通过 `all reduce` 将模型的输出进行相加，得到相同的输出结果。

在反向传播的时候，模型的 `grad output` 相同。由于是相加，所以所有卡的局部梯度都等于这个 grad。所以计算每个卡上的输入和权重的 gradient 都是正确的。不需要任何同步。由于输入是切分后的，这个是前面卡做的事情，他需要考虑如何将完整的输入 gradient 进行拼接，我们不需要考虑。

### Bias 处理

虽然我们是按照 `in feature` 进行切分的，但他的 bias 是 output feature 的形状。所以他的 bias 我们不切分，那么就存在一个现象了，这俩 bias 是在不同卡上是复制状态，应该保证参数的一致性。所以初始化的时候需要保证 bias 的一致，由于计算过程他们的输入是输出都是相同的，bias 计算的 gradient 必然相同，所以不用管。在计算到最终归越结果的时候，加上这个 bias 就可以了。

```python
    def forward(self, input_: torch.Tensor):
        if self.input_is_parallel:
            input_parallel = input_
        else:
            # split the last dim and scatter input tensor
            input_parallel = scatter_to_tensor_parallel_region(input_, self.tp_group)

        output_parallel = F.linear(input_parallel, self.weight)
		output = reduce_from_tensor_parallel_region(output_parallel, self.tp_group)

        if self.bias is not None:
            output = output + self.bias

        return output
```

## ColumnParallelLinear

ColumnLinear 按照列进行切分，将 out feature 切分后得到如图所示。

$$
Y = XW = X \underbrace{\begin{bmatrix} W_1 & W_2 & \cdots & W_n \end{bmatrix}}_{\text{权重按列切分}} = \begin{bmatrix} XW_1 & XW_2 & \cdots & XW_n \end{bmatrix} = \begin{bmatrix} Y_1 & Y_2 & \cdots & Y_n \end{bmatrix}
$$

### 切分方式

![Column Parallel Linear Split](png/Pasted%20image%2020260201135217.png)

### 前向计算和反向传播

![Column Parallel Linear Forward Backward](png/Pasted%20image%2020260201135638.png)

先回答输入和输出是否相同。

1. 输入状态：两卡输入 X 严格一致。    
2. 输出状态：
	- 若 `gather_output=True`，输出通过 `All-Gather` 恢复完整，各卡一致。
    - 若 `gather_output=False`，输出在列维度切分，各卡不一致（这是为了衔接 `RowParallel` 的高效模式）。
3. 反向传播同步：由于 X 在前向是被复制的，**其梯度在反向传播时必须经过 All-Reduce 累加**，这一点由 `copy_to_parallel_region` 里的 `Backward Hook` 自动完成。

### Bias 处理

由于 bias 是 out feature 的，所以直接进行切分就可以了。

```python
def forward(self, input_: torch.Tensor):
	input_parallel = copy_to_tensor_parallel_region(input_, self.tp_group)
	output_parallel = F.linear(input_parallel, weight=self.weight, bias=self.bias)
	if self.gather_output:
		output = gather_from_tensor_parallel_region(output_parallel, self.tp_group)
	else:
		output = output_parallel

	return output
```

## MLP

实现完两个 linear 后，后面都是对其进行的封装。

MLP 的输入是完整，`up linear` 先进行 `column linear` 得到分块的输出，然后再使用 `row linear` 进行计算得到最终结果。

![MLP with Parallel Linear](png/Pasted%20image%2020260201141021.png)

```python
self.up_proj = ColumnParallelLinear(
	hidden_size,
	ffn_hidden_size,
	mesh,
	bias=bias,
	gather_output=False,
	sequence_parallel=sequence_parallel,
)

self.down_proj = RowParallelLinear(
	ffn_hidden_size,
	hidden_size,
	mesh,
	bias=bias,
	input_is_parallel=True,
	sequence_parallel=sequence_parallel,
)

def forward(self, input_: torch.Tensor):
	intermediate = self.up_proj(input_)
	output = self.down_proj(intermediate)
	return output
```

## Attention

Attention 则是对 qkv 进行切分。不同 head 之间的计算本身就是独立的，假设有 12 个 head，最终是将 12 个 head 的输出进行拼接，得到原始输入 shape。所以我们可以将 head 分别放到不同的 rank 上进行单独计算，最终只需要在 hidden size 维度进行 concate 就可以了。

但 attention 除了 qkv 还有 project 矩阵，他需要对模型 attention 结果进行一个 linear 操作。所以他的输入是一个没有 concate 的结果，那么这个 linear 就跟 mlp 一样，必须是 row linear，最终结果再 all Reduce 相加。

![Parallel Attention](png/Pasted%20image%2020260201142536.png)

```python
class ParallelAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        max_position_embeddings: int,
        mesh: ProtoMesh,
        num_kv_heads: Optional[int] = None,
        sequence_parallel: bool = False,
        use_flash_attn: bool = False,
    ):
        super().__init__()
        self.mesh = mesh
        self.tp_size = mesh.tp_size
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.use_flash_attn = use_flash_attn

        self.num_kv_heads = (
            num_kv_heads if num_kv_heads is not None else num_attention_heads
        )
        self.n_rep = self.num_attention_heads // self.num_kv_heads
        self.head_dim = hidden_size // num_attention_heads

        assert self.num_attention_heads % self.tp_size == 0, (
            f"Query Heads ({num_attention_heads}) must be divisible by TP size ({self.tp_size})"
        )
        assert self.num_kv_heads % self.tp_size == 0, (
            f"KV Heads ({self.num_kv_heads}) must be divisible by TP size ({self.tp_size})"
        )

        self.num_heads_per_partition = self.num_attention_heads // self.tp_size
        self.num_kv_heads_per_partition = self.num_kv_heads // self.tp_size

        total_qkv_dim = (
            self.num_attention_heads + 2 * self.num_kv_heads
        ) * self.head_dim

        self.rotary_emb = RotaryEmbedding(
            dim=self.head_dim,
            max_position_embeddings=max_position_embeddings,
        )

        self.query_key_value = ColumnParallelLinear(
            hidden_size,
            total_qkv_dim,
            mesh,
            bias=False,
            gather_output=False,
            sequence_parallel=sequence_parallel,
        )

        self.project = RowParallelLinear(
            hidden_size,
            hidden_size,
            mesh=mesh,
            bias=False,
            input_is_parallel=True,
            sequence_parallel=sequence_parallel,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        is_causal: bool,
    ):
        qkv = self.query_key_value(hidden_states)

        q_dim = self.num_heads_per_partition * self.head_dim
        kv_dim = self.num_kv_heads_per_partition * self.head_dim

        query, key, value = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)

        query = rearrange(query, "b s (h d) -> b h s d", h=self.num_heads_per_partition)
        key = rearrange(key, "b s (h d) -> b h s d", h=self.num_kv_heads_per_partition)
        value = rearrange(
            value, "b s (h d) -> b h s d", h=self.num_kv_heads_per_partition
        )

        seq_len = query.shape[2]
        cos, sin = self.rotary_emb(query, seq_len=seq_len)
        query, key = apply_rotary_pos_emb(query, key, cos, sin)

        if self.n_rep > 1:
            key = repeat_kv(key, self.n_rep)
            value = repeat_kv(value, self.n_rep)

        if self.use_flash_attn:
            scaled_dot_product_attention = flash_attn_scaled_dot_product_attention
        else:
            scaled_dot_product_attention = F.scaled_dot_product_attention

        attn_output = scaled_dot_product_attention(
            query=query, key=key, value=value, is_causal=is_causal
        )

        attn_output = rearrange(attn_output, "b h s d -> b s (h d)")
        output = self.project(attn_output)
        return output
```

## Lm Head

由于 lm head 跟 embedding 是一个大小，所以 lm head 也需要进行切分，跟 embedding 一致，对 vocab size 进行切分，所以是 column linear。他的输入 shape 是 `b, s, h`，输出是 `b, s, vocab_size / tp`。

所以他的输出是不完整的，需要进行拼接。

1. 在计算 loss 之前对 lm head 的输出进行 all gather 拼接，得到最终结果，这样各卡的输入是相同了，loss 计算也相同了，得到的 loss 是一致的，但相当于所有卡都重复计算了一遍。
2. 不对输出进行拼接，计算 loss 则是各卡计算各卡的。最终将 loss 相加得到最终 loss。相当于 loss 函数也做了切分。

![Vocab Parallel Loss](png/Pasted%20image%2020260201151248.png)

整体流程图如上所示。

### LM Head 词表并行反向传播 (Vocab Parallel)

在 $W$ 按列切分，且 Loss 也是分布式计算的情况下，梯度的核心逻辑是：**利用全局归一化系数，计算局部概率，并精准扣除真值。**

核心梯度公式：对于第 $i$ 张显卡，其负责的局部 Logits $Y_i$ 的梯度为：

$$
\frac{\partial L}{\partial Y_i} = P_i - \mathbf{1}_{local}(y_{true})
$$

其中：

- **$P_i$ (局部概率)**: 利用全局信息算出的 Softmax 分片，$\displaystyle P_i = \frac{\exp(Y_i - M_{global})}{S_{global}}$。
- **$\mathbf{1}_{local}(y_{true})$ (局部掩码)**:
    - 若 $y_{true} \in \text{Rank}_i$ 的词表区间，该位置为 1。
    - 否则，该位置全为 0。

等价性证明：将各卡梯度拼接，即可还原全局标准梯度公式：

$$
\text{Concat}(\nabla Y_1, \dots, \nabla Y_n) = \text{Concat}(P_1, \dots, P_n) - \text{OneHot}(y_{true}) = P - \mathbf{1}_{y_{true}}
$$
