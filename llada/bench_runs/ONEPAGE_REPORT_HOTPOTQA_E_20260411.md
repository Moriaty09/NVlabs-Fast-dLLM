# Fast-dLLM LongBench HotpotQA_e 对比汇报（2026-04-11）

## 1) 任务与口径
- 任务：`longbench_hotpotqa_e`
- 样本数：`224`（full）
- 运行目录：`/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/20260410_longbench_hotpotqa_e_full_r1`

## 2) 结果总览

| 方法 | F1 | tok/s | NFE |
|---|---:|---:|---:|
| llada | 0.0963 | 0.438987 | 57344 |
| fastdllm_s32_th0p90 | 0.0830 | 18.950771 | 6640 |

对比（Fast-dLLM vs LLaDA）：
- 质量差值（F1）：`-0.0133`
- 速度提升：`43.169x`
- NFE 下降：`8.636x`

## 3) 结论
- 在 `hotpotqa_e` 这组 full 测试上，Fast-dLLM 实现了显著速度提升（`43.169x`）与 NFE 下降（`8.636x`）。
- 质量（F1）相对 baseline 有下降（`-0.0133`），说明该任务上当前参数（`steps=32, threshold=0.90`）存在质量-速度权衡。

## 4) 证据文件
- Baseline 日志：`/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/20260410_longbench_hotpotqa_e_full_r1/runs/long__longbench_hotpotqa_e__llada/run.log`
- Fast-dLLM 日志：`/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/20260410_longbench_hotpotqa_e_full_r1/runs/long__longbench_hotpotqa_e__fastdllm_s32_th0p90/run.log`
