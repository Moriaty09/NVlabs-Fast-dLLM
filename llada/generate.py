# Copyright 2025 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
# Modified from LLaDA repos: https://github.com/ML-GSAI/LLaDA

import torch
import numpy as np
import torch.nn.functional as F
import os
from transformers import AutoTokenizer, AutoModel
from model.modeling_llada import LLaDAModelLM

from torch.cuda import nvtx

try:
    from dpad_attention import dpad_active_key_len, dpad_enabled
except Exception:
    dpad_active_key_len = None
    dpad_enabled = None

def add_gumbel_noise(logits, temperature):
    '''
    The Gumbel max is a method for sampling categorical distributions.
    According to arXiv:2409.02908, for MDM, low-precision Gumbel Max improves perplexity score but reduces generation quality.
    Thus, we use float64.
    '''
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


# def get_num_transfer_tokens(mask_index, steps):
#     '''
#     In the reverse process, the interval [0, 1] is uniformly discretized into steps intervals.
#     Furthermore, because LLaDA employs a linear noise schedule (as defined in Eq. (8)),
#     the expected number of tokens transitioned at each step should be consistent.

#     This function is designed to precompute the number of tokens that need to be transitioned at each step.
#     '''
#     mask_num = mask_index.sum(dim=1, keepdim=True)

#     base = mask_num // steps
#     remainder = mask_num % steps

#     num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base

#     for i in range(mask_num.size(0)):
#         num_transfer_tokens[i, :remainder[i]] += 1

#     return num_transfer_tokens

def get_num_transfer_tokens(block_mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    """
    block_mask_index: (B, L) bool – which positions are masked in the current block
    returns: (B, steps) int – how many tokens to transfer at each step per batch item
    """
    device = block_mask_index.device
    dtype = torch.long

    total = block_mask_index.sum(dim=1)                  # (B,)
    base  = torch.div(total, steps, rounding_mode='floor')  # (B,)
    rem   = total - base * steps                         # (B,)

    # Start with base for all steps
    num_transfer_tokens = base.unsqueeze(1).expand(-1, steps).to(dtype)  # (B, steps)

    # Add +1 to the first `rem[b]` steps for each batch b — without tensor slicing
    cols = torch.arange(steps, device=device).unsqueeze(0)               # (1, steps)
    add_mask = cols < rem.unsqueeze(1)                                   # (B, steps)
    num_transfer_tokens = num_transfer_tokens + add_mask.to(dtype)       # (B, steps)

    return num_transfer_tokens



@ torch.no_grad()
def generate(model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
             remasking='low_confidence', mask_id=126336, threshold=None, factor=None, dpad=None, max_transfer_ratio=None, no_repeat_ngram_size=None, debug_trace=None, debug_label=None):
    '''
    Args:
        model: Mask predictor.
        prompt: A tensor of shape (1, L).
        steps: Sampling steps, less than or equal to gen_length.
        gen_length: Generated answer length.
        block_length: Block length, less than or equal to gen_length. If less than gen_length, it means using semi_autoregressive remasking.
        temperature: Categorical distribution sampling temperature.
        cfg_scale: Unsupervised classifier-free guidance scale.
        remasking: Remasking strategy. 'low_confidence' or 'random'.
        mask_id: The toke id of [MASK] is 126336.
    '''
    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    nfe = 0
    use_dpad = dpad_enabled(dpad) if dpad_enabled is not None else bool(dpad)
    for num_block in range(num_blocks):
        active_key_len = prompt.shape[1] + (num_block + 1) * block_length
        block_mask_index = (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)
        i = 0
        while True:
            nfe += 1
            mask_index = (x == mask_id)
            if use_dpad and dpad_active_key_len is not None:
                x_active = x[:, :active_key_len]
                mask_active = mask_index[:, :active_key_len]
                with dpad_active_key_len(active_key_len):
                    logits = model(x_active).logits
                mask_active[:, prompt.shape[1] + (num_block + 1) * block_length:] = 0
                if factor is None:
                    x0_active, transfer_active = get_transfer_index(logits, temperature, remasking, mask_active, x_active, num_transfer_tokens[:, i] if threshold is None else None, threshold, max_transfer_ratio, no_repeat_ngram_size, mask_id)
                else:
                    x0_active, transfer_active = get_transfer_index_dynamic(logits, temperature, remasking, mask_active, x_active, None, factor)
                append_transfer_debug(
                    debug_trace, debug_label, "generate", num_block, i, nfe,
                    prompt.shape[1], prompt.shape[1] + num_block * block_length,
                    prompt.shape[1] + (num_block + 1) * block_length,
                    mask_active, transfer_active, logits, x0_active, threshold,
                    num_transfer_tokens[:, i] if threshold is None and factor is None else None,
                    mask_id,
                )
                active_new = torch.where(transfer_active, x0_active, x_active)
                x = torch.cat([active_new, x[:, active_key_len:]], dim=1)
                i += 1
                if (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length] == mask_id).sum() == 0:
                    break
                continue
            else:
                logits = model(x).logits
            mask_index[:, prompt.shape[1] + (num_block + 1) * block_length:] = 0
            if factor is None:
                x0, transfer_index = get_transfer_index(logits, temperature, remasking, mask_index, x, num_transfer_tokens[:, i] if threshold is None else None, threshold, max_transfer_ratio, no_repeat_ngram_size, mask_id)
            else:
                x0, transfer_index = get_transfer_index_dynamic(logits, temperature, remasking, mask_index, x, None, factor)
            append_transfer_debug(
                debug_trace, debug_label, "generate", num_block, i, nfe,
                prompt.shape[1], prompt.shape[1] + num_block * block_length,
                prompt.shape[1] + (num_block + 1) * block_length,
                mask_index, transfer_index, logits, x0, threshold,
                num_transfer_tokens[:, i] if threshold is None and factor is None else None,
                mask_id,
            )
            x[transfer_index] = x0[transfer_index]
            i += 1
            if (x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length] == mask_id).sum() == 0:
                break
    return x, nfe



@ torch.no_grad()
def generate_with_prefix_cache(model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
             remasking='low_confidence', mask_id=126336, threshold=None, factor=None, dpad=None, max_transfer_ratio=None, no_repeat_ngram_size=None):
    '''
    Args:
        model: Mask predictor.
        prompt: A tensor of shape (1, L).
        steps: Sampling steps, less than or equal to gen_length.
        gen_length: Generated answer length.
        block_length: Block length, less than or equal to gen_length. If less than gen_length, it means using semi_autoregressive remasking.
        temperature: Categorical distribution sampling temperature.
        cfg_scale: Unsupervised classifier-free guidance scale.
        remasking: Remasking strategy. 'low_confidence' or 'random'.
        mask_id: The toke id of [MASK] is 126336.
    '''
    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    nfe = 0
    use_dpad = dpad_enabled(dpad) if dpad_enabled is not None else bool(dpad)
            
    for num_block in range(num_blocks):
        current_block_start = prompt.shape[1] + num_block * block_length
        current_block_end = current_block_start + block_length

        block_mask_index = (x[:, current_block_start:current_block_end] == mask_id)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)

        if use_dpad and dpad_active_key_len is not None:
            x_active = x[:, :current_block_end]
            with dpad_active_key_len(current_block_end):
                output = model(x_active, use_cache=True)
        else:
            x_active = x
            output = model(x, use_cache=True)
        past_key_values = output.past_key_values

        mask_index = (x_active == mask_id)
        if not use_dpad:
            mask_index[:, current_block_end:] = 0
        if factor is None:
            x0, transfer_index = get_transfer_index(output.logits, temperature, remasking, mask_index, x_active, num_transfer_tokens[:, 0] if threshold is None else None, threshold, max_transfer_ratio, no_repeat_ngram_size, mask_id)
        else:
            x0, transfer_index = get_transfer_index_dynamic(output.logits, temperature, remasking, mask_index, x_active, None, factor)
        x_active_new = torch.where(transfer_index, x0, x_active)
        x = torch.cat([x_active_new, x[:, current_block_end:]], dim=1) if use_dpad else x_active_new

        new_past_key_values = []
        for i in range(len(past_key_values)):
            new_past_key_values.append(())
            for j in range(len(past_key_values[i])):
                new_past_key_values[i] += (past_key_values[i][j][:, :, :current_block_start],)
        
        past_key_values = new_past_key_values
        nfe += 1
        
        i = 1
        while True:
            if (x[:, current_block_start:current_block_end] == mask_id).sum() == 0:
                break
            nfe += 1
            mask_index = (x[:, current_block_start:] == mask_id)
            mask_index[:, block_length:] = 0

            logits = model(x[:, current_block_start:], past_key_values=past_key_values, use_cache=True).logits

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1) # b, l

            if factor is None:
                x0, transfer_index = get_transfer_index(logits, temperature, remasking, mask_index, 
                                                x[:, current_block_start:], num_transfer_tokens[:, i] if threshold is None else None, threshold, max_transfer_ratio, no_repeat_ngram_size, mask_id)
            else:
                x0, transfer_index = get_transfer_index_dynamic(logits, temperature, remasking, mask_index, 
                                                x[:, current_block_start:], None, factor)
            x[:, current_block_start:][transfer_index] = x0[transfer_index]
            
            i += 1


    return x, nfe


def append_transfer_debug(
    debug_trace,
    debug_label,
    path,
    block,
    step,
    nfe,
    prompt_len,
    block_start,
    block_end,
    mask_index,
    transfer_index,
    logits,
    x0,
    threshold,
    quota,
    mask_id,
):
    if debug_trace is None:
        return

    with torch.no_grad():
        row_events = []
        confidence = None
        if logits is not None and x0 is not None:
            try:
                confidence = gather_argmax_confidence(logits, x0)
            except Exception:
                confidence = None

        for row in range(int(mask_index.shape[0])):
            row_mask = mask_index[row]
            row_transfer = transfer_index[row]
            selected = row_transfer.nonzero(as_tuple=True)[0]
            block_local_start = max(0, int(block_start) - int(prompt_len))
            block_local_end = max(0, int(block_end) - int(prompt_len))

            if mask_index.shape[1] == (block_end - block_start):
                block_mask_remaining_before = int(row_mask.sum().item())
                block_transfer_count = int(row_transfer.sum().item())
            else:
                block_mask = row_mask[int(block_start):int(block_end)]
                block_transfer = row_transfer[int(block_start):int(block_end)]
                block_mask_remaining_before = int(block_mask.sum().item())
                block_transfer_count = int(block_transfer.sum().item())

            conf_stats = {}
            if confidence is not None and selected.numel() > 0:
                vals = confidence[row, selected].to(torch.float32)
                conf_stats = {
                    "selected_conf_min": float(vals.min().item()),
                    "selected_conf_mean": float(vals.mean().item()),
                    "selected_conf_max": float(vals.max().item()),
                }

            quota_value = None
            if quota is not None:
                try:
                    quota_value = int(quota[row].item())
                except Exception:
                    quota_value = None

            row_events.append({
                "row": row,
                "mask_remaining_before": int(row_mask.sum().item()),
                "transfer_count": int(row_transfer.sum().item()),
                "block_mask_remaining_before": block_mask_remaining_before,
                "block_transfer_count": block_transfer_count,
                "mask_remaining_after": int((row_mask & ~row_transfer).sum().item()),
                "block_local_start": block_local_start,
                "block_local_end": block_local_end,
                "quota": quota_value,
                **conf_stats,
            })

        debug_trace.append({
            "label": debug_label,
            "path": path,
            "block": int(block),
            "step": int(step),
            "nfe": int(nfe),
            "prompt_len": int(prompt_len),
            "block_start": int(block_start),
            "block_end": int(block_end),
            "threshold": None if threshold is None else float(threshold),
            "mask_width": int(mask_index.shape[1]),
            "rows": row_events,
        })

@torch.no_grad()
def generate_with_dual_cache(
    model, prompt, steps=128, gen_length=128, block_length=128, temperature=0.,
    remasking="low_confidence", mask_id=126336, threshold=None, factor=None, dpad=None, max_transfer_ratio=None, no_repeat_ngram_size=None, threshold_finish_block=False, strict_threshold=False, debug_trace=None, debug_label=None
):
    B = prompt.shape[0]
    Lp = int(prompt.shape[1])  # Python int, not Tensor
    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps_per_block = steps // num_blocks

    # x: (B, Lp + gen_length)
    x = torch.full((B, Lp + gen_length), mask_id, dtype=torch.long, device=model.device)
    x[:, :Lp] = prompt

    nfe = 0
    use_dpad = dpad_enabled(dpad) if dpad_enabled is not None else bool(dpad)

    for nb in range(num_blocks):
        s = Lp + nb * block_length
        e = s + block_length

        # Masks/indices for the current block
        block_mask_index = (x[:, s:e] == mask_id)  # (B, block_length)
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps_per_block)  # (B, steps_per_block)

        # 1) Warm KV-cache on the full prefix once per block
        if use_dpad and dpad_active_key_len is not None:
            x_active = x[:, :e]
            with dpad_active_key_len(e):
                out_full = model(x_active, use_cache=True)
        else:
            x_active = x
            out_full = model(x, use_cache=True)
        past_key_values = out_full.past_key_values
        nfe += 1

        # Build a replace_position tensor indicating the block range (static slice)
        replace_position = torch.zeros_like(x_active, dtype=torch.bool)
        replace_position[:, s:e] = True  # boolean mask (not a dynamic slice bound)

        # Step 0 initializes all currently visible masked positions. Restricting this
        # to the current block changes Fast-dLLM's decoding trajectory and hurts recall.
        global_mask_index = (x_active == mask_id)

        if factor is None:
            quota0 = None if threshold is not None else num_transfer_tokens[:, 0]  # (B,)
            x0, transfer_index = get_transfer_index(
                out_full.logits, temperature, remasking, global_mask_index, x_active, quota0, threshold, max_transfer_ratio, no_repeat_ngram_size, mask_id, strict_threshold
            )
        else:
            x0, transfer_index = get_transfer_index_dynamic(
                out_full.logits, temperature, remasking, global_mask_index, x_active, None, factor
            )
        append_transfer_debug(
            debug_trace, debug_label, "dual_cache", nb, 0, nfe, Lp, s, e,
            global_mask_index, transfer_index, out_full.logits, x0, threshold,
            quota0 if factor is None else None,
            mask_id,
        )

        # In-place update via torch.where (no tensor-slice assignment with mask)
        x = torch.cat([torch.where(transfer_index, x0, x_active), x[:, e:]], dim=1)

        # 2) Semi-autoregressive refinement, fixed number of steps (graph-friendly)
        #    Each iteration runs on the current block with KV-cache and replace_position
        for i in range(1, steps_per_block):
            # Evaluate logits only for current block with cache
            if (x[:, s:e] == mask_id).sum() == 0:
                break
            logits_blk = model(
                x[:, s:e], past_key_values=past_key_values, use_cache=True, replace_position=replace_position
            ).logits  # shape expected by get_transfer_index*

            # Mask and quota for this step (all tensor ops)
            mask_blk = (x[:, s:e] == mask_id)  # (B, block_length)

            if factor is None:
                quota_i = None if threshold is not None else num_transfer_tokens[:, i]  # (B,)
                x0_blk, transfer_idx_blk = get_transfer_index(
                    logits_blk, temperature, remasking, mask_blk, x[:, s:e], quota_i, threshold, max_transfer_ratio, no_repeat_ngram_size, mask_id, strict_threshold
                )
            else:
                x0_blk, transfer_idx_blk = get_transfer_index_dynamic(
                    logits_blk, temperature, remasking, mask_blk, x[:, s:e], None, factor
                )
            append_transfer_debug(
                debug_trace, debug_label, "dual_cache", nb, i, nfe + 1, Lp, s, e,
                mask_blk, transfer_idx_blk, logits_blk, x0_blk, threshold,
                quota_i if factor is None else None,
                mask_id,
            )

            # Merge back into x[:, s:e] using torch.where (no masked slice assignment)
            blk_old = x[:, s:e]
            blk_new = torch.where(transfer_idx_blk, x0_blk, blk_old)
            x = torch.cat([x[:, :s], blk_new, x[:, e:]], dim=1)  # static concatenation

            nfe += 1

        finish_step = steps_per_block
        while threshold_finish_block and threshold is not None and factor is None and (x[:, s:e] == mask_id).sum() > 0:
            logits_blk = model(
                x[:, s:e], past_key_values=past_key_values, use_cache=True, replace_position=replace_position
            ).logits
            mask_blk = (x[:, s:e] == mask_id)
            quota_finish = torch.ones((B,), device=x.device, dtype=torch.long)
            x0_blk, transfer_idx_blk = get_transfer_index(
                logits_blk, temperature, remasking, mask_blk, x[:, s:e], quota_finish, None, max_transfer_ratio, no_repeat_ngram_size, mask_id
            )
            append_transfer_debug(
                debug_trace, debug_label, "dual_cache_finish_block", nb, finish_step, nfe + 1, Lp, s, e,
                mask_blk, transfer_idx_blk, logits_blk, x0_blk, None, quota_finish, mask_id,
            )
            blk_old = x[:, s:e]
            blk_new = torch.where(transfer_idx_blk, x0_blk, blk_old)
            x = torch.cat([x[:, :s], blk_new, x[:, e:]], dim=1)
            nfe += 1
            finish_step += 1

    return x, nfe



def get_transfer_index(
    logits: torch.Tensor,
    temperature: float,
    remasking: str,
    mask_index: torch.Tensor,   # (B, L) bool
    x: torch.Tensor,            # (B, L) long
    num_transfer_tokens,        # (B,) or (B,1) long tensor, or None when threshold is used
    threshold: float = None,
    max_transfer_ratio: float = None,
    no_repeat_ngram_size: int = None,
    mask_id: int = 126336,
    strict_threshold: bool = False,
):
    """
    Returns:
        x0: (B, L) long — proposed tokens
        transfer_index: (B, L) bool — which positions to update this step
    """
    # 1) Sample proposal x0
    # Gumbel-noise for exploration; if temperature==0, add_gumbel_noise should no-op
    logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
    x0 = torch.argmax(logits_with_noise, dim=-1)  # (B, L), long

    # 2) Confidence for chosen tokens (or random)
    if remasking == "low_confidence":
        x0_p = gather_argmax_confidence(logits, x0)
    elif remasking == "random":
        x0_p = torch.rand(x0.shape, device=x0.device, dtype=torch.float32)  # (B, L)
    else:
        raise NotImplementedError(remasking)

    # Only modify masked spots; keep others as original x and set their confidence to -inf
    x0 = torch.where(mask_index, x0, x)

    neg_inf = torch.tensor(torch.finfo(x0_p.dtype).min, device=x0_p.device, dtype=x0_p.dtype)
    confidence = torch.where(mask_index, x0_p, neg_inf)  # (B, L)

    # 3) Pick positions to transfer (vectorized)
    if threshold is not None:
        # Transfer all masked positions whose confidence >= threshold
        # (No top-k; purely threshold-based)
        transfer_index = mask_index & (confidence >= threshold)

        if not strict_threshold:
            # at least one token is transferred "always unmask max c^i"
            max_conf_indices = torch.argmax(confidence, dim=1, keepdim=True) # (B, 1)
            force_mask = torch.zeros_like(transfer_index).scatter_(1, max_conf_indices, True)

            # (Above Threshold) OR (Is Max Confidence)
            transfer_index = transfer_index | force_mask

        # Safety: do not unmask something that was not masked (consider fully unmasked rows)
        transfer_index = transfer_index & mask_index
        transfer_index = cap_transfer_index(transfer_index, confidence, mask_index, max_transfer_ratio)
        transfer_index = suppress_repeated_ngram_transfers(
            transfer_index, confidence, x0, x, no_repeat_ngram_size, mask_id
        )

        return x0, transfer_index

    # Else: per-row top-k with varying k (num_transfer_tokens), fully batched
    if num_transfer_tokens is None:
        raise ValueError("num_transfer_tokens must be a tensor when threshold is None.")

    # Ensure shape (B,) long
    if num_transfer_tokens.dim() == 2 and num_transfer_tokens.size(1) == 1:
        num_transfer_tokens = num_transfer_tokens.squeeze(1)
    num_transfer_tokens = num_transfer_tokens.to(dtype=torch.long, device=confidence.device)
    num_transfer_tokens = torch.clamp(num_transfer_tokens, min=0)

    # Sort confidences descending (masked positions are valid; others are -inf)
    # idx: (B, L) gives positions in original sequence sorted by confidence
    values, idx = torch.sort(confidence, dim=1, descending=True)

    B, L = confidence.shape
    # Build a mask that is True for the first k[b] columns in each row (sorted order)
    cols = torch.arange(L, device=confidence.device).unsqueeze(0).expand(B, L)   # (B, L)
    k_expanded = num_transfer_tokens.unsqueeze(1).expand(B, L)                   # (B, L)
    select_sorted = cols < k_expanded                                            # (B, L) bool

    # Scatter the sorted True/False back to original column order
    # Use integer scatter then cast to bool (scatter_ on bool can be finicky across versions)
    transfer_int = torch.zeros(B, L, device=confidence.device, dtype=torch.int8) # (B, L)
    transfer_int = transfer_int.scatter(1, idx, select_sorted.to(torch.int8))
    transfer_index = transfer_int.bool() & mask_index  # ensure we never select unmasked

    return x0, transfer_index

def gather_argmax_confidence(logits: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
    logits_f = logits.to(torch.float32)
    chosen = torch.gather(logits_f, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
    normalizer = torch.logsumexp(logits_f, dim=-1)
    return torch.exp(chosen - normalizer)

def cap_transfer_index(
    transfer_index: torch.Tensor,
    confidence: torch.Tensor,
    mask_index: torch.Tensor,
    max_transfer_ratio: float = None,
) -> torch.Tensor:
    if max_transfer_ratio is None:
        return transfer_index
    ratio = float(max_transfer_ratio)
    if ratio <= 0 or ratio >= 1:
        return transfer_index

    capped = torch.zeros_like(transfer_index)
    mask_counts = mask_index.sum(dim=1)
    for row in range(transfer_index.shape[0]):
        selected = int(transfer_index[row].sum().item())
        if selected == 0:
            continue
        max_k = max(1, int(torch.ceil(mask_counts[row].float() * ratio).item()))
        if selected <= max_k:
            capped[row] = transfer_index[row]
            continue
        row_conf = torch.where(transfer_index[row], confidence[row], torch.tensor(torch.finfo(confidence.dtype).min, device=confidence.device, dtype=confidence.dtype))
        keep = torch.topk(row_conf, k=max_k).indices
        capped[row, keep] = True
    return capped & mask_index

def suppress_repeated_ngram_transfers(
    transfer_index: torch.Tensor,
    confidence: torch.Tensor,
    x0: torch.Tensor,
    x: torch.Tensor,
    no_repeat_ngram_size: int = None,
    mask_id: int = 126336,
) -> torch.Tensor:
    if no_repeat_ngram_size is None:
        return transfer_index
    ngram = int(no_repeat_ngram_size)
    if ngram <= 1:
        return transfer_index

    filtered = torch.zeros_like(transfer_index)
    for row in range(transfer_index.shape[0]):
        seq = x[row].clone()
        selected = transfer_index[row].nonzero(as_tuple=True)[0]
        if selected.numel() == 0:
            continue
        scores = confidence[row, selected]
        order = selected[torch.argsort(scores, descending=True)]
        for pos_t in order:
            pos = int(pos_t.item())
            candidate = x0[row, pos]
            if int(candidate.item()) == mask_id:
                continue
            old = seq[pos].clone()
            seq[pos] = candidate
            if _creates_repeated_ngram(seq, pos, ngram, mask_id):
                seq[pos] = old
                continue
            filtered[row, pos] = True
    return filtered & transfer_index

def _creates_repeated_ngram(seq: torch.Tensor, pos: int, ngram: int, mask_id: int) -> bool:
    length = int(seq.numel())
    if length < ngram:
        return False

    window_start = max(0, pos - ngram + 1)
    window_end = min(pos, length - ngram) + 1
    existing = set()
    for start in range(0, length - ngram + 1):
        gram = seq[start:start + ngram]
        if (gram == mask_id).any():
            continue
        tup = tuple(int(v) for v in gram.tolist())
        if window_start <= start < window_end:
            if tup in existing:
                return True
            continue
        existing.add(tup)

    seen_local = set()
    for start in range(window_start, window_end):
        gram = seq[start:start + ngram]
        if (gram == mask_id).any():
            continue
        tup = tuple(int(v) for v in gram.tolist())
        if tup in existing or tup in seen_local:
            return True
        seen_local.add(tup)
    return False

def get_transfer_index_dynamic(logits, temperature, remasking, mask_index, x, num_transfer_tokens, factor=1):
    logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
    x0 = torch.argmax(logits_with_noise, dim=-1) # b, l
    if remasking == 'low_confidence':
        x0_p = gather_argmax_confidence(logits, x0)
    elif remasking == 'random':
        x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
    else:
        raise NotImplementedError(remasking)
    
    x0 = torch.where(mask_index, x0, x)
    confidence = torch.where(mask_index, x0_p, -np.inf)

    transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
    num_transfer_tokens = mask_index.sum(dim=1, keepdim=True)
    
    for j in range(confidence.shape[0]):
        num_tokens = int(num_transfer_tokens[j].item())
        if num_tokens == 0:
            continue
        
        ns=list(range(1,num_transfer_tokens[j]+1))
        es=[factor/(n+1) for n in ns]
        threshs=[1-e for e in es]

        # at least one token is transferred
        threshs[0]=-1
        sorted_confidence=torch.sort(confidence[j][mask_index[j]],dim=-1,descending=True)[0]
        assert len(sorted_confidence)==len(threshs)
        for top_i in range(len(threshs)):
            if sorted_confidence[top_i]<threshs[top_i]:
                break

        if top_i == 0 or top_i == len(threshs)-1:
            top_i+=1

        _, select_index = torch.topk(confidence[j], k=top_i)
        transfer_index[j, select_index] = True

    return x0, transfer_index

def main():
    device = 'cuda'

    # model = LLaDAModelLM.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
    # tokenizer = AutoTokenizer.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True)

    model = LLaDAModelLM.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', trust_remote_code=True)
    prompt = "Lily can run 12 kilometers per hour for 4 hours. After that, she runs 6 kilometers per hour. How many kilometers can she run in 8 hours?"

    # Add special tokens for the Instruct model. The Base model does not require the following two lines.
    m = [{"role": "user", "content": prompt}, ]
    prompt = tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)

    input_ids = tokenizer(prompt)['input_ids']
    input_ids = torch.tensor(input_ids).to(device).unsqueeze(0)
    with torch.inference_mode():
        nvtx.range_push("INFER")

        out = generate_with_dual_cache(model, input_ids, steps=128, gen_length=128, block_length=32, temperature=0., remasking='low_confidence')
    
        torch.cuda.synchronize()
        nvtx.range_pop()
    print(tokenizer.batch_decode(out[0][:, input_ids.shape[1]:], skip_special_tokens=True)[0])

if __name__ == '__main__':
    main()
