import math

import torch
import triton
import triton.language as tl
from einops import rearrange


@triton.jit
def flash_attn_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    O_ptr,
    L_ptr,
    stride_qb,
    stride_qq,
    stride_qd,
    stride_kb,
    stride_kk,
    stride_kd,
    stride_vb,
    stride_vk,
    stride_vd,
    stride_ob,
    stride_oq,
    stride_od,
    stride_lb,
    stride_lq,
    N_QUERIES,
    N_KEYS,
    scale,
    is_causal: tl.constexpr,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
):
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    Q_block_ptr = tl.make_block_ptr(
        base=Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    K_block_ptr = tl.make_block_ptr(
        base=K_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    V_block_ptr = tl.make_block_ptr(
        base=V_ptr + batch_index * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    O_block_ptr = tl.make_block_ptr(
        base=O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    L_block_ptr = tl.make_block_ptr(
        base=L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )

    Q_tile = tl.load(Q_block_ptr, boundary_check=(0, 1), padding_option="zero")
    O_tile = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    L_tile = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
    m_tile = tl.full((Q_TILE_SIZE,), float("-inf"), dtype=tl.float32)

    for j in range(tl.cdiv(N_KEYS, K_TILE_SIZE)):
        K_tile = tl.load(K_block_ptr, boundary_check=(0, 1), padding_option="zero")
        V_tile = tl.load(V_block_ptr, boundary_check=(0, 1), padding_option="zero")

        S_tile = (
            tl.dot(Q_tile, tl.trans(K_tile)) * scale
        )  # shape: [Q_TILE_SIZE, K_TILE_SIZE]

        if is_causal:
            rows = query_tile_index * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
            cols = j * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
            mask = rows[:, None] >= cols[None, :]
            S_tile = tl.where(mask, S_tile, float("-inf"))

        # update max value
        m_tile_pre = m_tile
        m_tile = tl.maximum(m_tile_pre, tl.max(S_tile, axis=1))
        m_diff = tl.exp(m_tile_pre - m_tile)
        P_tile = tl.exp(S_tile - m_tile[:, None])

        # update O and L
        O_tile = O_tile * m_diff[:, None]
        O_tile = tl.dot(P_tile.to(V_tile.dtype), V_tile, acc=O_tile)
        L_tile = L_tile * m_diff + tl.sum(P_tile, axis=1)

        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

    O_tile = O_tile / L_tile[:, None]
    L_tile = tl.log(L_tile) + m_tile

    tl.store(O_block_ptr, O_tile.to(O_block_ptr.type.element_ty), boundary_check=(0, 1))
    tl.store(L_block_ptr, L_tile, boundary_check=(0,))


@torch.compile
def pytorch_backward(Q, K, V, O, L, dO, is_causal=False):
    scale = 1 / math.sqrt(Q.size(-1))
    S = Q @ K.transpose(-2, -1) * scale
    if is_causal:
        Nq, Nk = Q.size(-2), K.size(-2)
        mask = torch.triu(
            torch.ones((Nq, Nk), device=Q.device, dtype=torch.bool), diagonal=1
        )
        mask = mask.unsqueeze(0)
        S.masked_fill_(mask, float("-inf"))
    P = torch.exp(S - L.unsqueeze(-1))
    dV = P.transpose(-2, -1) @ dO
    dP = dO @ V.transpose(-2, -1)
    D = torch.sum(dO * O, dim=-1, keepdim=True)
    dS = P * (dP - D)
    dQ = dS @ K * scale
    dK = dS.transpose(-2, -1) @ Q * scale
    return dQ, dK, dV


class FalshAttentionTriton(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, is_causal=False
    ):
        ctx.Q_shape = Q.shape
        ctx.K_shape = K.shape
        ctx.V_shape = V.shape

        Q = rearrange(Q, pattern="... q d -> (...) q d")
        K = rearrange(K, pattern="... k d -> (...) k d")
        V = rearrange(V, pattern="... k d -> (...) k d")

        assert Q.size(-1) == K.size(-1) == V.size(-1), "dim mismatch"
        assert K.size(1) == V.size(1), "key and value size mismatch"
        assert Q.is_cuda and K.is_cuda and V.is_cuda, "cpu device not support"

        O = torch.empty_like(Q, device=Q.device, dtype=Q.dtype)
        L = torch.empty(Q.shape[:-1], device=Q.device, dtype=torch.float32)

        BATCH_SIZE, N_QUERIES, D = Q.shape
        N_KEYS = V.size(1)
        SCALE = 1 / math.sqrt(D)

        Q_TILE_SIZE = K_TILE_SIZE = 16
        grid = (int((N_QUERIES + Q_TILE_SIZE - 1) / Q_TILE_SIZE), BATCH_SIZE)
        flash_attn_kernel[grid](
            Q,
            K,
            V,
            O,
            L,
            *Q.stride(),
            *K.stride(),
            *V.stride(),
            *O.stride(),
            *L.stride(),
            N_QUERIES=N_QUERIES,
            N_KEYS=N_KEYS,
            scale=SCALE,
            is_causal=is_causal,
            D=triton.next_power_of_2(D),
            Q_TILE_SIZE=Q_TILE_SIZE,
            K_TILE_SIZE=K_TILE_SIZE,
        )
        O = O.view(ctx.Q_shape).contiguous()
        
        ctx.save_for_backward(Q, K, V, O, L)
        ctx.is_causal = is_causal
        return O

    @staticmethod
    def backward(ctx, dO):
        Q, K, V, O, L = ctx.saved_tensors
        is_causal = ctx.is_causal
        dQ, dK, dV = pytorch_backward(Q, K, V, O, L, dO, is_causal)
        dQ = dQ.view(ctx.Q_shape)
        dK = dK.view(ctx.K_shape)
        dV = dV.view(ctx.V_shape)
        return dQ, dK, dV, None

def flash_attn_scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    is_causal: bool = False,
):
    return FalshAttentionTriton.apply(query, key, value, is_causal)
