# Fast-dLLM 复现进展一页汇报（2026-04-11）

## 1) 目标与当前状态
- 目标：对齐 Fast-dLLM 官方 issue/paper 口径，完成短任务与长任务的质量/速度对比。
- 当前状态：
  - GSM8K（paper 口径 4 组设置）已完成。
  - LongBench（`longbench_qasper_e`、`longbench_hotpotqa_e`，各 224 条）已完成。
  - HumanEval 尚未形成一组完全同口径的最终全量复现报告（待补）。

## 2) 短任务结果（GSM8K，5-shot，gen_length=256）

| 方法 | strict-match | flexible-extract | tok/s | NFE |
|---|---:|---:|---:|---:|
| 01_llada_baseline | 0.404852 | 0.780136 | 5.913 | 337664 |
| 02_cache_only | 0.379833 | 0.774071 | 16.730 | 337664 |
| 03_parallel_only | 0.426080 | 0.780895 | 19.265 | 103430 |
| 04_fastdllm_cache_parallel | 0.376801 | 0.786960 | 39.508 | 113087 |

对比（Fast-dLLM vs LLaDA baseline）：
- strict-match 质量差值：`-0.028052`
- flexible-extract 质量差值：`+0.006823`
- 速度提升：`6.682x`
- NFE 下降：`2.986x`

## 3) 长任务结果（LongBench，limit=224）

### 3.1 `longbench_qasper_e`

| 方法 | F1 | tok/s | NFE |
|---|---:|---:|---:|
| llada | 0.103488 | 0.617 | 57344 |
| fastdllm_s32_th0p90 | 0.141391 | 23.083 | 6878 |

对比（Fast-dLLM vs LLaDA）：
- 质量差值：`+0.037903`
- 速度提升：`37.406x`
- NFE 下降：`8.337x`

### 3.2 `longbench_hotpotqa_e`

| 方法 | F1 | tok/s | NFE |
|---|---:|---:|---:|
| llada | 0.096300 | 0.438987 | 57344 |
| fastdllm_s32_th0p90 | 0.083000 | 18.950771 | 6640 |

对比（Fast-dLLM vs LLaDA）：
- 质量差值：`-0.013300`
- 速度提升：`43.169x`
- NFE 下降：`8.636x`

## 4) 关键结论（可对外）
- 在当前环境与数据下，Fast-dLLM 在长任务上实现了稳定且显著的速度提升（约 `37x~43x`）与 NFE 下降（约 `8.3x~8.6x`）。
- 长任务质量表现存在任务差异：`qasper_e` 上 F1 提升（`+0.0379`），`hotpotqa_e` 上 F1 下降（`-0.0133`）。
- 在 GSM8K 上，Fast-dLLM 的 strict-match 略低于 baseline，但 flexible-extract 略高，整体呈现“速度大幅提升，质量基本可比”的趋势。
- 复现链路已可稳定跑通；此前长任务 OOM 已通过实现侧内存优化（缓存释放 + softmax 精度策略）解决到可完成全量。

## 5) 证据文件（可审计）
- GSM8K 汇总：`/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/20260408_paper_row1_gsm8k_full_rerun3/summary.md`
- LongBench(`qasper_e`) 汇总：`/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/20260409_longbench_qasper_e_full_r1/summary.md`
- LongBench(`qasper_e`) 最终报告：`/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/20260409_longbench_qasper_e_full_r1/final_report_fastdllm_s32_th0p90.md`
- LongBench(`hotpotqa_e`) 运行目录：`/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/20260410_longbench_hotpotqa_e_full_r1`
- LongBench(`hotpotqa_e`) 一页汇总：`/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/ONEPAGE_REPORT_HOTPOTQA_E_20260411.md`
- 本页文档：`/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/ONEPAGE_REPORT_20260410.md`

## 6) 下一步建议
- 补齐 HumanEval 同口径全量复现，形成“短（GSM8K+HumanEval）+长（LongBench）”完整闭环。
- 对 `hotpotqa_e` 做参数扫描（如 `steps`、`threshold`、是否 dual cache），寻找更优质量-速度折中点。
- 如需对齐论文主表，可在相同硬件上补充一次重复实验并给出方差区间。
