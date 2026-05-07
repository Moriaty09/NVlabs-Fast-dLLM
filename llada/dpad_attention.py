from __future__ import annotations

import contextlib
import contextvars
import os
from dataclasses import dataclass
from typing import Iterator, Optional

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


_ACTIVE_KEY_LEN: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar(
    "fastdllm_dpad_active_key_len", default=None
)


@dataclass(frozen=True)
class DPadMask:
    query_len: int
    key_len: int
    active_key_len: int
    window: int = 0

    def keep_block(self, q_start: int, k_start: int, block_q: int, block_k: int) -> bool:
        if k_start >= self.active_key_len:
            return False
        if self.window <= 0:
            return True
        q_end = q_start + block_q
        k_end = k_start + block_k
        return k_start < q_end + self.window and k_end > q_start - self.window


def get_block_mask(
    query_len: int,
    key_len: int,
    active_key_len: Optional[int] = None,
    window: int = 0,
) -> DPadMask:
    if active_key_len is None:
        active_key_len = key_len
    active_key_len = max(0, min(int(active_key_len), int(key_len)))
    return DPadMask(
        query_len=int(query_len),
        key_len=int(key_len),
        active_key_len=active_key_len,
        window=max(0, int(window)),
    )


@contextlib.contextmanager
def dpad_active_key_len(active_key_len: Optional[int]) -> Iterator[None]:
    token = _ACTIVE_KEY_LEN.set(None if active_key_len is None else int(active_key_len))
    try:
        yield
    finally:
        _ACTIVE_KEY_LEN.reset(token)


def current_active_key_len() -> Optional[int]:
    return _ACTIVE_KEY_LEN.get()


def dpad_enabled(explicit: Optional[bool] = None) -> bool:
    if explicit is not None:
        return bool(explicit)
    return os.environ.get("FASTDLLM_DPAD", "0").lower() in {"1", "true", "yes", "on"}


if TRITON_AVAILABLE:

    @triton.jit
    def _dpad_attention_fwd_kernel(
        Q,
        K,
        V,
        O,
        stride_qb: tl.constexpr,
        stride_qh: tl.constexpr,
        stride_qt: tl.constexpr,
        stride_qd: tl.constexpr,
        stride_kb: tl.constexpr,
        stride_kh: tl.constexpr,
        stride_kt: tl.constexpr,
        stride_kd: tl.constexpr,
        stride_vb: tl.constexpr,
        stride_vh: tl.constexpr,
        stride_vt: tl.constexpr,
        stride_vd: tl.constexpr,
        stride_ob: tl.constexpr,
        stride_oh: tl.constexpr,
        stride_ot: tl.constexpr,
        stride_od: tl.constexpr,
        n_q_heads: tl.constexpr,
        n_kv_heads: tl.constexpr,
        query_len: tl.constexpr,
        key_len: tl.constexpr,
        active_key_len: tl.constexpr,
        sm_scale: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        batch = pid_bh // n_q_heads
        q_head = pid_bh - batch * n_q_heads
        kv_head = q_head // (n_q_heads // n_kv_heads)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        q_ptrs = Q + batch * stride_qb + q_head * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=(offs_m[:, None] < query_len) & (offs_d[None, :] < BLOCK_D), other=0.0)

        m_i = tl.full((BLOCK_M,), -float("inf"), tl.float32)
        l_i = tl.zeros((BLOCK_M,), tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)

        for start_n in range(0, active_key_len, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            k_ptrs = K + batch * stride_kb + kv_head * stride_kh + offs_n[None, :] * stride_kt + offs_d[:, None] * stride_kd
            v_ptrs = V + batch * stride_vb + kv_head * stride_vh + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd
            k = tl.load(k_ptrs, mask=(offs_n[None, :] < active_key_len) & (offs_d[:, None] < BLOCK_D), other=0.0)
            v = tl.load(v_ptrs, mask=(offs_n[:, None] < active_key_len) & (offs_d[None, :] < BLOCK_D), other=0.0)

            qk = tl.dot(q, k) * sm_scale
            qk = tl.where(offs_n[None, :] < active_key_len, qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij

        acc = acc / l_i[:, None]
        o_ptrs = O + batch * stride_ob + q_head * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od
        tl.store(o_ptrs, acc, mask=(offs_m[:, None] < query_len) & (offs_d[None, :] < BLOCK_D))


def _fallback_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    active_key_len: int,
    dropout_p: float,
) -> torch.Tensor:
    k = k[:, :, :active_key_len, :]
    v = v[:, :, :active_key_len, :]
    if q.size(1) != k.size(1):
        repeat = q.size(1) // k.size(1)
        k = k.repeat_interleave(repeat, dim=1, output_size=q.size(1))
        v = v.repeat_interleave(repeat, dim=1, output_size=q.size(1))
    return F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=dropout_p, is_causal=False)


def dpad_attention_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    active_key_len: Optional[int] = None,
    dropout_p: float = 0.0,
    force_triton: bool = False,
) -> torch.Tensor:
    if active_key_len is None:
        active_key_len = current_active_key_len()
    if active_key_len is None:
        active_key_len = k.shape[-2]
    active_key_len = max(1, min(int(active_key_len), int(k.shape[-2])))

    if dropout_p != 0.0 or not TRITON_AVAILABLE or not q.is_cuda:
        return _fallback_attention(q, k, v, active_key_len, dropout_p)

    head_dim = q.shape[-1]
    if head_dim not in (16, 32, 64, 128) or q.dtype not in (torch.float16, torch.bfloat16):
        if force_triton:
            raise ValueError(f"unsupported DPad Triton shape/dtype: head_dim={head_dim}, dtype={q.dtype}")
        return _fallback_attention(q, k, v, active_key_len, dropout_p)

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    out = torch.empty_like(q)

    batch, n_q_heads, query_len, _ = q.shape
    n_kv_heads = k.shape[1]
    grid = (triton.cdiv(query_len, 16), batch * n_q_heads)
    _dpad_attention_fwd_kernel[grid](
        q,
        k,
        v,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        n_q_heads,
        n_kv_heads,
        query_len,
        k.shape[-2],
        active_key_len,
        head_dim**-0.5,
        BLOCK_M=16,
        BLOCK_N=64,
        BLOCK_D=head_dim,
        num_warps=4,
        num_stages=3,
    )
    return out
