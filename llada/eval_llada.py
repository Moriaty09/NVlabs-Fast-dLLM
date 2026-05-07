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

'''
This file is inspired by the code from https://github.com/ML-GSAI/SMDM
'''
import accelerate
import torch
import re
from pathlib import Path
import random
import numpy as np
import torch.nn.functional as F
from datasets import Dataset
from lm_eval.__main__ import cli_evaluate
from lm_eval.api.instance import Instance
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from tqdm import tqdm
import os
from transformers import AutoTokenizer, AutoModel, AutoConfig
from generate import generate, generate_with_prefix_cache, generate_with_dual_cache
from model.modeling_llada import LLaDAModelLM
import json
import time
from collections import Counter
def set_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def repetition_ratio(text, n=3):
    tokens = text.split()
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    counts = Counter(grams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / max(1, len(grams))


def dedup_repeated_text(text, min_words=4):
    text = text.strip()
    if not text:
        return text

    parts = re.split(r'(?<=[.!?])\s+|\n+', text)
    kept = []
    seen = set()
    for part in parts:
        item = part.strip()
        if not item:
            continue
        key = re.sub(r'\s+', ' ', item.lower())
        if len(key.split()) >= min_words and key in seen:
            continue
        seen.add(key)
        kept.append(item)

    collapsed = ' '.join(kept).strip() or text
    words = collapsed.split()
    for span in range(min(32, len(words) // 2), min_words - 1, -1):
        out = []
        i = 0
        changed = False
        while i < len(words):
            gram = words[i:i + span]
            if len(gram) == span and i + 2 * span <= len(words) and words[i + span:i + 2 * span] == gram:
                out.extend(gram)
                i += 2 * span
                changed = True
                while i + span <= len(words) and words[i:i + span] == gram:
                    i += span
                continue
            out.append(words[i])
            i += 1
        words = out
        if changed:
            break
    return ' '.join(words).strip()


@register_model("llada_dist")
class LLaDAEvalHarness(LM):
    def __init__(
        self,
        model_path='',
        mask_id=126336,
        max_length=4096,
        batch_size=32,
        mc_num=128,
        is_check_greedy=True,
        steps=1024,
        gen_length=1024,
        block_length=1024,
        remasking='low_confidence',
        device="cuda",
        use_cache=False,
        threshold=None,
        factor=None,
        save_dir=None,
        show_speed=False,
        dual_cache=False,
        dpad=False,
        max_transfer_ratio=None,
        no_repeat_ngram_size=None,
        dedup_repetition=False,
        quality_guard=False,
        min_answer_tokens=32,
        max_repetition_3gram=0.35,
        fallback_steps=None,
        fallback_mode="dual_cache",
        trajectory_debug=False,
        trajectory_debug_dir=None,
        threshold_finish_block=False,
        strict_threshold=False,
        **kwargs,
    ):
        '''
        Args:
            model_path: LLaDA-8B-Base model path.
            mask_id: The token id of [MASK] is 126336.
            max_length: the max sequence length.
            batch_size: mini batch size.
            mc_num: Monte Carlo estimation iterations
            is_check_greedy: For certain metrics like LAMBADA, the evaluation requires the model to verify whether the answer 
                             is generated through greedy sampling conditioned on the prompt (note that this differs from conditional
                             generation). We implement this verification through the suffix_greedy_prediction() function, which 
                             returns a True/False judgment used for accuracy calculation. 
                             When is_check_greedy is set to True, the lm-evaluation-harness library automatically invokes this function. 
                             However, since none of the metrics in the LLaDA paper (https://arxiv.org/abs/2502.09992) require this functionality, 
                             we recommend setting is_check_greedy to False. This configuration causes suffix_greedy_prediction() to return False 
                             by default, significantly accelerating the evaluation process.
            cfg_scale: Unsupervised classifier-free guidance scale.
        '''
        super().__init__()

        accelerator = accelerate.Accelerator()
        if accelerator.num_processes > 1:
            self.accelerator = accelerator
        else:
            self.accelerator = None
        
        model_kwargs = {}
        if self.accelerator is not None:
            model_kwargs.update({'device_map': {'': f'{self.accelerator.device}'}})
        config = AutoConfig.from_pretrained(model_path)
        config.flash_attention = True
        self.model = LLaDAModelLM.from_pretrained(model_path, trust_remote_code=True, torch_dtype=torch.bfloat16, config=config, **model_kwargs)
        self.model.eval()

        self.device = torch.device(device)
        if self.accelerator is not None:
            self.model = self.accelerator.prepare(self.model)
            self.device = torch.device(f'{self.accelerator.device}')
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes
        else: 
            self.model = self.model.to(device)
            self._rank = 0
            self._world_size = 1

        self.mask_id = mask_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        self.mc_num = mc_num
        self.batch_size = int(batch_size)
        assert mc_num % self.batch_size == 0
        self.sampling_eps = 0.
        self.max_length = max_length
        self.is_check_greedy = is_check_greedy

        self.steps = steps
        self.gen_length = gen_length
        self.block_length = block_length
        self.remasking = remasking
        self.use_cache = use_cache
        self.threshold = threshold
        self.factor = factor
        self.is_instruct = True if 'instruct' in model_path.lower() else False
        self.save_dir = save_dir
        self.show_speed = show_speed
        self.dual_cache = dual_cache
        self.dpad = dpad
        self.max_transfer_ratio = max_transfer_ratio
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self.dedup_repetition = dedup_repetition
        self.quality_guard = quality_guard
        self.min_answer_tokens = min_answer_tokens
        self.max_repetition_3gram = max_repetition_3gram
        self.fallback_steps = fallback_steps
        self.fallback_mode = fallback_mode
        self.trajectory_debug = trajectory_debug
        self.trajectory_debug_dir = trajectory_debug_dir
        self.threshold_finish_block = threshold_finish_block
        self.strict_threshold = strict_threshold
        if self.trajectory_debug and self.trajectory_debug_dir is not None:
            os.makedirs(self.trajectory_debug_dir, exist_ok=True)
    @property
    def rank(self):
        return self._rank
    
    @property
    def world_size(self):
        return self._world_size

    def _write_trajectory_debug(self, record):
        if not self.trajectory_debug:
            return
        if self.trajectory_debug_dir is None:
            return
        path = os.path.join(self.trajectory_debug_dir, f"rank_{self.rank}.jsonl")
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _forward_process(self, batch, prompt_index):
        b, l = batch.shape

        target_len = (l - prompt_index.sum()).item()
        k = torch.randint(1, target_len + 1, (), device=batch.device)

        x = torch.round(torch.linspace(float(k), k + (b - 1) * (target_len / b), steps=b, device=batch.device)).long()
        x = ((x - 1) % target_len) + 1
        assert x.min() >= 1 and x.max() <= target_len

        indices = torch.arange(target_len, device=batch.device).repeat(b, 1)
        is_mask = indices < x.unsqueeze(1)

        for i in range(b):
            is_mask[i] = is_mask[i][torch.randperm(target_len)]

        is_mask = torch.cat((torch.zeros(b, prompt_index.sum(), dtype=torch.bool, device=batch.device), is_mask), dim=1)

        noisy_batch = torch.where(is_mask, self.mask_id, batch)

        return noisy_batch, (x / target_len).unsqueeze(1).repeat(1, l)

    @torch.no_grad()
    def get_logits(self, batch, prompt_index):
        if self.cfg > 0.:
            assert len(prompt_index) == batch.shape[1]
            prompt_index = prompt_index.unsqueeze(0).repeat(batch.shape[0], 1)
            un_batch = batch.clone()
            un_batch[prompt_index] = self.mask_id
            batch = torch.cat([batch, un_batch])

        logits = self.model(batch).logits

        if self.cfg > 0.:
            logits, un_logits = torch.chunk(logits, 2, dim=0)
            logits = un_logits + (self.cfg + 1) * (logits - un_logits)
        return logits[:, :batch.shape[1]]

    @torch.no_grad()
    def get_loglikelihood(self, prefix, target):
        seq = torch.concatenate([prefix, target])[None, :]
        seq = seq.repeat((self.batch_size, 1)).to(self.device)

        prompt_index = torch.arange(seq.shape[1], device=self.device) < len(prefix)

        loss_acc = []
        for _ in range(self.mc_num // self.batch_size):
            perturbed_seq, p_mask = self._forward_process(seq, prompt_index)

            mask_indices = perturbed_seq == self.mask_id

            logits = self.get_logits(perturbed_seq, prompt_index)

            loss = F.cross_entropy(logits[mask_indices], seq[mask_indices], reduction='none') / p_mask[mask_indices]
            loss = loss.sum() / self.batch_size
            loss_acc.append(loss.item())

        return - sum(loss_acc) / len(loss_acc)

    @torch.no_grad()
    def suffix_greedy_prediction(self, prefix, target):
        if not self.is_check_greedy:
            return False

        seq = torch.full((1, len(prefix) + len(target)), self.mask_id, device=self.device)
        prompt_index = torch.arange(seq.shape[1], device=self.device) < len(prefix)
        prefix, target = prefix.to(self.device), target.to(self.device)
        seq[0, :len(prefix)] = prefix

        for i in range(len(target)):
            mask_index = (seq == self.mask_id)
            logits = self.get_logits(seq, prompt_index)[mask_index]
            x0 = torch.argmax(logits, dim=-1)

            p = torch.softmax(logits.to(torch.float32), dim=-1)
            confidence = torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)).squeeze(dim=-1)
            _, index = torch.sort(confidence, descending=True)
            x0[index[1:]] = self.mask_id
            seq[mask_index] = x0.clone()
        correct = target == seq[0, len(prefix):]
        correct = torch.all(correct)
        return correct

    def _encode_pair(self, context, continuation):
        n_spaces = len(context) - len(context.rstrip())
        if n_spaces > 0:
            continuation = context[-n_spaces:] + continuation
            context = context[:-n_spaces]

        whole_enc = self.tokenizer(context + continuation)["input_ids"]
        context_enc = self.tokenizer(context)["input_ids"]

        context_enc_len = len(context_enc)
        continuation_enc = whole_enc[context_enc_len:]

        return context_enc, continuation_enc

    def loglikelihood(self, requests):
        def _tokenize(e):
            prefix, target = self._encode_pair(e["prefix"], e["target"])
            return {
                "prefix_text": e["prefix"],
                "target_text": e["target"],
                "prefix": prefix,
                "target": target,
            }

        ds = []
        ds = [{"prefix": req.args[0], "target": req.args[1]} for req in requests]
        ds = Dataset.from_list(ds)
        ds = ds.map(_tokenize)
        ds = ds.with_format("torch")
        prompt_len = [len(x["prefix"]) + len(x["target"]) for x in ds]

        assert max(prompt_len) <= 4096

        out = []
        with torch.no_grad():
            for elem in tqdm(ds, desc="Computing likelihood..."):
                prefix = elem["prefix"]
                target = elem["target"]

                ll = self.get_loglikelihood(prefix, target)

                is_target_greedy_dec = self.suffix_greedy_prediction(prefix, target)

                out.append((ll, 1.0 if is_target_greedy_dec else 0.0))
        torch.cuda.empty_cache()
        return out

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError
    
    
    def generate_until(self, requests):
        output = []
        num_tokens = 0
        num_nfe = 0
        processed_count = 0
        if self.save_dir is not None:
            os.makedirs(self.save_dir, exist_ok=True)
            rank = self.rank
            save_path = os.path.join(self.save_dir, f'rank_{rank}.jsonl')
            print(f"save_path: {save_path}")
            if os.path.exists(save_path):
                print(f"load from {save_path}")
                with open(save_path, 'r', encoding='utf-8') as f:
                    output = [json.loads(line) for line in f]
                    processed_count = len(output)
                print(f"processed_count: {processed_count}")
        
        batched_requests = [[]]
        for i, req in enumerate(tqdm(requests, desc="Batching...")):
            if i < processed_count:
                continue
            batched_requests[-1].append(req)
            if len(batched_requests[-1]) == self.batch_size:
                batched_requests.append([])
        
        if len(batched_requests[-1]) == 0:
            batched_requests.pop()

        if self.show_speed and self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start_time = time.time()

        for batch in tqdm(batched_requests, desc="Generating..."):
            batched_input_ids = []
            max_len = 0
            pad_len = []
            for req in batch:
                question = req.args[0]
                if self.is_instruct:
                    m = [{"role": "user", "content": question}]
                    user_input = self.tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
                    input_ids = self.tokenizer(user_input)['input_ids']
                else:
                    user_input = question
                    input_ids = self.tokenizer(user_input)['input_ids']
                batched_input_ids.append(input_ids)
                max_len = max(max_len, len(input_ids))
                pad_len.append(max_len - len(input_ids))
            
            # pad batched_input_ids to the same length
            batched_input_ids = [torch.cat([torch.full((1, max_len - len(input_ids)), self.tokenizer.pad_token_id, dtype=torch.long, device=self.device), torch.tensor(input_ids, dtype=torch.long, device=self.device).unsqueeze(0)], dim=1) for input_ids in batched_input_ids]
            batched_input_ids = torch.cat(batched_input_ids, dim=0)
            batched_input_ids = batched_input_ids.to(self.device)
            
            if self.batch_size == 1:
                attention_mask = None
            else:
                attention_mask = torch.zeros((batched_input_ids.shape[0], 1, max_len+self.gen_length, max_len+self.gen_length), device=self.device, dtype=torch.bool)
                for i in range(len(pad_len)):
                    attention_mask[i, :, pad_len[i]:, pad_len[i]:] = True


            stop_tokens = req.args[1]['until']
            input_ids = batched_input_ids
            batch_start_index = len(output)
            main_debug_trace = [] if self.trajectory_debug else None
            if self.use_cache:
                if self.dual_cache:
                    generated_answer, nfe = generate_with_dual_cache(self.model, input_ids, steps=self.steps, gen_length=self.gen_length, block_length=self.block_length, 
                                        temperature=0, remasking=self.remasking, mask_id=self.mask_id, threshold=self.threshold, factor=self.factor, dpad=self.dpad, max_transfer_ratio=self.max_transfer_ratio, no_repeat_ngram_size=self.no_repeat_ngram_size, threshold_finish_block=self.threshold_finish_block, strict_threshold=self.strict_threshold, debug_trace=main_debug_trace, debug_label="main")
                else:
                    generated_answer, nfe = generate_with_prefix_cache(self.model, input_ids, steps=self.steps, gen_length=self.gen_length, block_length=self.block_length, 
                                        temperature=0, remasking=self.remasking, mask_id=self.mask_id, threshold=self.threshold, factor=self.factor, dpad=self.dpad, max_transfer_ratio=self.max_transfer_ratio, no_repeat_ngram_size=self.no_repeat_ngram_size)
            else:
                generated_answer, nfe = generate(self.model, input_ids, steps=self.steps, gen_length=self.gen_length, block_length=self.block_length, 
                                        temperature=0, remasking=self.remasking, mask_id=self.mask_id, threshold=self.threshold, factor=self.factor, dpad=self.dpad, max_transfer_ratio=self.max_transfer_ratio, no_repeat_ngram_size=self.no_repeat_ngram_size, debug_trace=main_debug_trace, debug_label="main")

            if self.is_instruct and 'task_id' in req.doc and str(req.doc['task_id']).lower().startswith('humaneval'):
                generated_answer_ids = generated_answer[:, input_ids.shape[1]:]
                if self.show_speed:
                    num_tokens += (generated_answer_ids != 126081).sum()
                    num_nfe += nfe
                batched_generated_answer = [self.tokenizer.decode(generated_answer_ids[i], skip_special_tokens=True) for i in range(len(generated_answer_ids))]
                if self.dedup_repetition:
                    batched_generated_answer = [dedup_repeated_text(answer) for answer in batched_generated_answer]
            else:
                batched_generated_answer = []
                sample_token_counts = []
                sample_rep3 = []
                for i in range(len(generated_answer)):
                    generated_answer_i = self.tokenizer.decode(generated_answer[i][input_ids.shape[1]:], skip_special_tokens=False)
                    for stop_seq in stop_tokens:
                        if stop_seq in generated_answer_i:
                            generated_answer_i = generated_answer_i.split(stop_seq)[0]
                    generated_answer_ids = torch.tensor(self.tokenizer(generated_answer_i)["input_ids"])
                    if self.show_speed:
                        num_tokens += (generated_answer_ids != 126081).sum()
                        num_nfe += nfe
                    generated_answer_i = self.tokenizer.decode(generated_answer_ids, skip_special_tokens=True)
                    if self.dedup_repetition:
                        generated_answer_i = dedup_repeated_text(generated_answer_i)
                    sample_token_counts.append(len(self.tokenizer(generated_answer_i)["input_ids"]))
                    sample_rep3.append(repetition_ratio(generated_answer_i, 3))
                    batched_generated_answer.append(generated_answer_i)

                if self.quality_guard and self.use_cache and self.dual_cache:
                    needs_retry = [
                        (tok_count < self.min_answer_tokens) or (rep > self.max_repetition_3gram)
                        for tok_count, rep in zip(sample_token_counts, sample_rep3)
                    ]
                    if self.trajectory_debug:
                        self._write_trajectory_debug({
                            "kind": "main_generation",
                            "batch_start_index": batch_start_index,
                            "batch_size": len(batched_generated_answer),
                            "nfe": int(nfe),
                            "sample_token_counts": sample_token_counts,
                            "sample_repetition_3gram": sample_rep3,
                            "needs_retry": needs_retry,
                            "trace": main_debug_trace or [],
                        })
                    if any(needs_retry):
                        retry_steps = int(self.fallback_steps or max(self.steps * 2, self.steps + 32))
                        retry_steps = max(self.block_length, retry_steps)
                        retry_steps = ((retry_steps + self.block_length - 1) // self.block_length) * self.block_length
                        fallback_mode = str(self.fallback_mode)
                        if fallback_mode not in ("dual_cache", "original_generate"):
                            raise ValueError(f"Unsupported fallback_mode: {fallback_mode}")
                        print(f"quality_guard_retry: count={sum(needs_retry)} steps={retry_steps} threshold=None fallback_mode={fallback_mode}")
                        for retry_idx, retry in enumerate(needs_retry):
                            if not retry:
                                continue
                            retry_input = input_ids[retry_idx:retry_idx + 1]
                            retry_debug_trace = [] if self.trajectory_debug else None
                            pre_retry_text = batched_generated_answer[retry_idx]
                            if fallback_mode == "dual_cache":
                                retry_answer, retry_nfe = generate_with_dual_cache(
                                    self.model,
                                    retry_input,
                                    steps=retry_steps,
                                    gen_length=self.gen_length,
                                    block_length=self.block_length,
                                    temperature=0,
                                    remasking=self.remasking,
                                    mask_id=self.mask_id,
                                    threshold=None,
                                    factor=None,
                                    dpad=self.dpad,
                                    max_transfer_ratio=self.max_transfer_ratio,
                                    no_repeat_ngram_size=None,
                                    threshold_finish_block=False,
                                    strict_threshold=False,
                                    debug_trace=retry_debug_trace,
                                    debug_label="retry",
                                )
                            else:
                                retry_answer, retry_nfe = generate(
                                    self.model,
                                    retry_input,
                                    steps=retry_steps,
                                    gen_length=self.gen_length,
                                    block_length=self.block_length,
                                    temperature=0,
                                    remasking=self.remasking,
                                    mask_id=self.mask_id,
                                    threshold=None,
                                    factor=None,
                                    dpad=True,
                                    max_transfer_ratio=self.max_transfer_ratio,
                                    no_repeat_ngram_size=None,
                                    debug_trace=retry_debug_trace,
                                    debug_label="retry",
                                )
                            retry_text = self.tokenizer.decode(retry_answer[0][retry_input.shape[1]:], skip_special_tokens=False)
                            for stop_seq in stop_tokens:
                                if stop_seq in retry_text:
                                    retry_text = retry_text.split(stop_seq)[0]
                            retry_text = self.tokenizer.decode(self.tokenizer(retry_text)["input_ids"], skip_special_tokens=True)
                            if self.dedup_repetition:
                                retry_text = dedup_repeated_text(retry_text)
                            batched_generated_answer[retry_idx] = retry_text
                            num_nfe += retry_nfe
                            if self.trajectory_debug:
                                self._write_trajectory_debug({
                                    "kind": "quality_guard_retry",
                                    "sample_index": batch_start_index + retry_idx,
                                    "batch_row": retry_idx,
                                    "fallback_mode": fallback_mode,
                                    "retry_nfe": int(retry_nfe),
                                    "pre_retry_tokens": int(sample_token_counts[retry_idx]),
                                    "pre_retry_rep3": float(sample_rep3[retry_idx]),
                                    "pre_retry_text": pre_retry_text,
                                    "retry_text": retry_text,
                                    "retry_tokens": len(self.tokenizer(retry_text)["input_ids"]),
                                    "retry_rep3": repetition_ratio(retry_text, 3),
                                    "trace": retry_debug_trace or [],
                                })
                            print(f"quality_guard_retry_done: sample={retry_idx} retry_nfe={retry_nfe} fallback_mode={fallback_mode}")
                elif self.trajectory_debug:
                    self._write_trajectory_debug({
                        "kind": "main_generation",
                        "batch_start_index": batch_start_index,
                        "batch_size": len(batched_generated_answer),
                        "nfe": int(nfe),
                        "sample_token_counts": sample_token_counts,
                        "sample_repetition_3gram": sample_rep3,
                        "needs_retry": None,
                        "trace": main_debug_trace or [],
                    })

            # output.append(generated_answer)
            output.extend(batched_generated_answer)

            if self.save_dir is not None:
                # Incrementally save newly generated answers
                with open(save_path, 'a', encoding='utf-8') as f:
                    for generated_answer in batched_generated_answer:
                        f.write(json.dumps(generated_answer, ensure_ascii=False) + '\n')

            for i in range(len(batched_generated_answer)):
                print('=' * 20)
                # print('question: ', question)
                print('answer: ', batched_generated_answer[i])
                if self.show_speed:
                    sample_ids = self.tokenizer(batched_generated_answer[i])["input_ids"]
                    print('sample_generated_tokens: ', len(sample_ids))
                    print('sample_decoded_chars: ', len(batched_generated_answer[i]))
                    print('sample_repetition_3gram: ', repetition_ratio(batched_generated_answer[i], 3))
                print('nfe: ', nfe)
                print('avg nfe: ', num_nfe / len(output))
                print('=' * 20, end='\n\n')
            # self.accelerator.wait_for_everyone()

            # Long-context runs can accumulate large CUDA memory reservations over
            # many requests; proactively release per-request tensors to reduce OOM.
            del generated_answer
            del batched_input_ids
            del input_ids
            if attention_mask is not None:
                del attention_mask
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        end_time = time.time()
        if self.show_speed:
            print(f"Total number of tokens generated: {num_tokens}")
            print(f"Total time taken: {end_time - start_time} seconds")
            print(f"Tokens per second: {num_tokens / (end_time - start_time)}")
            print(f"Total NFE is {num_nfe}")
            if self.device.type == "cuda":
                peak_allocated = torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
                peak_reserved = torch.cuda.max_memory_reserved(self.device) / (1024 ** 3)
                print(f"Peak allocated GB: {peak_allocated}")
                print(f"Peak reserved GB: {peak_reserved}")
            
        return output


if __name__ == "__main__":
    cli_evaluate()
    
