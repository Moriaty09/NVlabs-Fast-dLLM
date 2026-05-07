from __future__ import annotations

import argparse
import gc
import time
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from dpad_attention import dpad_attention_fwd
from generate import generate_with_dual_cache
from model.modeling_llada import LLaDAModelLM


@dataclass
class RunStats:
    elapsed_s: float
    peak_allocated_gb: float
    output_tokens: int
    nfe: int

    @property
    def tokens_per_s(self) -> float:
        return self.output_tokens / self.elapsed_s if self.elapsed_s > 0 else 0.0


def require_cuda() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available in this process; cannot validate Triton DPad.")


def kernel_equivalence(device: str, dtype: torch.dtype, atol: float, rtol: float) -> None:
    torch.manual_seed(0)
    shapes = [
        (1, 4, 2, 16, 64, 10),
        (1, 32, 16, 32, 128, 64),
        (2, 32, 32, 64, 128, 96),
    ]
    for batch, heads, kv_heads, q_len, k_len, active_len in shapes:
        head_dim = 64
        q = torch.randn(batch, heads, q_len, head_dim, device=device, dtype=dtype)
        k = torch.randn(batch, kv_heads, k_len, head_dim, device=device, dtype=dtype)
        v = torch.randn(batch, kv_heads, k_len, head_dim, device=device, dtype=dtype)
        out = dpad_attention_fwd(q, k, v, active_key_len=active_len, force_triton=True)
        ref_k = k[:, :, :active_len, :].repeat_interleave(heads // kv_heads, dim=1)
        ref_v = v[:, :, :active_len, :].repeat_interleave(heads // kv_heads, dim=1)
        ref = F.scaled_dot_product_attention(q, ref_k, ref_v, attn_mask=None, dropout_p=0.0, is_causal=False)
        torch.cuda.synchronize()
        max_err = (out.float() - ref.float()).abs().max().item()
        ok = torch.allclose(out.float(), ref.float(), atol=atol, rtol=rtol)
        print(
            f"kernel batch={batch} heads={heads}/{kv_heads} q={q_len} k={k_len} active={active_len}: "
            f"max_err={max_err:.6g} ok={ok}"
        )
        if not ok:
            raise SystemExit("DPad Triton kernel equivalence check failed.")


def cuda_run(fn: Callable[[], Tuple[torch.Tensor, int]], prompt_len: int) -> RunStats:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    out, nfe = fn()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / (1024**3)
    output_tokens = int((out[:, prompt_len:] != 126081).sum().item())
    del out
    torch.cuda.empty_cache()
    return RunStats(elapsed, peak, output_tokens, int(nfe))


def generation_smoke(args: argparse.Namespace) -> None:
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = LLaDAModelLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    ).to(args.device).eval()

    prompt_text = args.prompt
    if "instruct" in args.model.lower():
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            add_generation_prompt=True,
            tokenize=False,
        )
    prompt = torch.tensor(tokenizer(prompt_text)["input_ids"], device=args.device, dtype=torch.long).unsqueeze(0)
    prompt_len = prompt.shape[1]
    print(f"prompt_len={prompt_len} gen_length={args.gen_length} steps={args.steps} block_length={args.block_length}")

    runs: Dict[str, RunStats] = {}
    selected = (("baseline", False), ("dpad", True))
    if args.only == "baseline":
        selected = (("baseline", False),)
    elif args.only == "dpad":
        selected = (("dpad", True),)
    for label, dpad in selected:
        print(f"running {label}...")
        stats = cuda_run(
            lambda dpad=dpad: generate_with_dual_cache(
                model,
                prompt,
                steps=args.steps,
                gen_length=args.gen_length,
                block_length=args.block_length,
                temperature=0.0,
                remasking="low_confidence",
                threshold=args.threshold,
                dpad=dpad,
                max_transfer_ratio=args.max_transfer_ratio,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
            ),
            prompt_len,
        )
        runs[label] = stats
        print(
            f"{label}: elapsed={stats.elapsed_s:.3f}s peak={stats.peak_allocated_gb:.3f}GB "
            f"tokens={stats.output_tokens} tok/s={stats.tokens_per_s:.3f} nfe={stats.nfe}"
        )

    if "baseline" in runs and "dpad" in runs:
        base = runs["baseline"]
        dpad = runs["dpad"]
        mem_ratio = dpad.peak_allocated_gb / base.peak_allocated_gb if base.peak_allocated_gb else 0.0
        speedup = dpad.tokens_per_s / base.tokens_per_s if base.tokens_per_s else 0.0
        print(f"summary: peak_mem_ratio={mem_ratio:.3f} speedup={speedup:.3f}x")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate DPad Triton attention and generation memory.")
    parser.add_argument("--model", default="/home/liyuelinxuan/models/LLaDA-8B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--kernel-only", action="store_true")
    parser.add_argument("--skip-kernel", action="store_true")
    parser.add_argument("--gen-length", type=int, default=256)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--block-length", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--max-transfer-ratio", type=float, default=None)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=None)
    parser.add_argument("--only", choices=["baseline", "dpad", "both"], default="both")
    parser.add_argument("--prompt", default="Solve 123 + 456. Show the final answer only.")
    parser.add_argument("--atol", type=float, default=2e-2)
    parser.add_argument("--rtol", type=float, default=2e-2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    require_cuda()
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    if not args.skip_kernel:
        kernel_equivalence(args.device, dtype, args.atol, args.rtol)
    if not args.kernel_only:
        generation_smoke(args)


if __name__ == "__main__":
    main()
