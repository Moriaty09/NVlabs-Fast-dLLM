# Benchmark Guide: LLaDA vs Fast-dLLM

This guide targets the following comparison dimensions:

1. Dataset type: short-context vs long-context
2. Methods: LLaDA baseline vs Fast-dLLM
3. Metrics: quality and speed

## 1) Ready-to-run script

Use:

```bash
cd /home/liyuelinxuan/Fast-dLLM/llada
./benchmark_llada_fastdllm.sh --gpu 1
```

Outputs are written to:

```text
/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/<run_name>/
```

Key files:

- `summary.md`: compact table for quick reading
- `summary.csv`: full table for plotting
- `final_report.md`: final comparison report with `quality_delta` and `speedup_x`
- `final_report.csv`: per-task delta/speedup table
- `final_report.json`: structured data for automation/plotting
- `runs/*/run.log`: raw runtime logs
- `runs/*/result.json`: lm-eval metrics

## 2) Recommended benchmark matrix

Default matrix:

- Short tasks: `gsm8k,humaneval`
- Long tasks: `scrolls_qasper`
- Methods:
  - `llada`: baseline decoding
  - `fastdllm`: `use_cache=True, dual_cache=True, threshold=0.9`

## 3) Quick vs Full

### Quick smoke benchmark

For pipeline validation:

```bash
./benchmark_llada_fastdllm.sh --mode quick --limit-short 20 --limit-long 20
```

### Full benchmark

For report-quality numbers:

```bash
./benchmark_llada_fastdllm.sh --mode full
```

The script now auto-generates final report files in the same run directory:

- `final_report.md`
- `final_report.csv`
- `final_report.json`

You can also regenerate the final report manually:

```bash
python3 build_final_report.py --run-dir bench_runs/<run_name>
```

## 4) Quality-First Parameter Sweep

When you need to find a better quality/speed tradeoff, use:

```bash
./benchmark_llada_fastdllm_quality_sweep.sh \
  --mode quick \
  --fast-steps-list 8,16,32,64 \
  --threshold-list 0.90,0.95,0.98
```

Key outputs in run dir:

- `summary.md` / `summary.csv`: all baseline + variant raw rows
- `final_report_fastdllm_*.md`: per-variant final report (quality delta + speedup)
- `sweep_overview.md` / `sweep_overview.csv`: cross-variant ranking overview

Tip: set `--include-long 1` only when your long-task dataset pipeline is ready.

## 5) Metric interpretation

- Quality:
  - `gsm8k`: usually exact match style metric
  - `humaneval`: pass@k style metric
  - `scrolls_qasper`: `f1`
- Speed:
  - `Tokens per second`
  - `Total NFE` (diffusion forward passes)

For Fast-dLLM, expected behavior is:

- similar quality (small drop acceptable depending on task/params)
- higher tokens/s
- lower total NFE

## 6) About LongBench

Current local `lm_eval` task set does not include built-in LongBench tasks.
For immediate long-context evaluation, this setup uses `SCROLLS` tasks (e.g. `scrolls_qasper`).

If you later need strict LongBench reproduction, add a dedicated LongBench eval pipeline and keep the same two-method comparison protocol.
