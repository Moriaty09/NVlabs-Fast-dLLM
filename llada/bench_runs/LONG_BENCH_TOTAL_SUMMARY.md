# Fast-dLLM LongBench 总汇总一页汇报（2026-04-12）

## 1) 目标与当前状态
- 目标：将已跑通的 LongBench 结果统一汇总，并按任务对比 `llada` 与 `fastdllm_s32_th0p90` 的质量/速度/NFE。
- 当前状态：
  - 已纳入 8 份 LongBench 汇总（共 26 条有效记录，均为 `status=ok`）。
  - 覆盖任务：`longbench_qasper_e`、`longbench_hotpotqa_e`、`longbench_2wikimqa_e`、`longbench_passage_retrieval_en_e`、`longbench_triviaqa_e`、`longbench_gov_report_e`、`longbench_trec_e`、`longbench_repobench_p_e`。

## 2) 统计口径
- 数据来源：`LONG_BENCH_TOTAL_SUMMARY.csv` 与各 run 目录下 `results_*.json` + `run.log`。
- 对比口径（逐任务）：
  - 优先选 `full` 跑次；无 full 时选更大 `limit` 的跑次作为代表值。
  - 质量差值：`fastdllm - llada`（同一任务同一 metric）。
  - 速度提升：`fastdllm_tok/s / llada_tok/s`。
  - NFE 下降：`1 - fastdllm_nfe / llada_nfe`。

## 3) 各任务对比（代表跑次）

| 任务 | 代表 run | metric | llada 质量 | fastdllm 质量 | 质量差值 | llada tok/s | fastdllm tok/s | 速度提升 | llada NFE | fastdllm NFE | NFE 下降 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| longbench_2wikimqa_e | 20260411_longbench_pack6_smoke20 | f1,none | 0.162040 | 0.098554 | -0.063486 | 0.624614 | 29.713457 | 47.571x | 5120 | 577 | 88.73% |
| longbench_gov_report_e | 20260411_longbench_pack6_smoke20 | rouge_l,none | 0.205495 | 0.132265 | -0.073230 | 2.372660 | 51.503201 | 21.707x | 5120 | 637 | 87.56% |
| longbench_hotpotqa_e | 20260410_longbench_hotpotqa_e_full_r1 | f1,none | 0.096326 | 0.082955 | -0.013371 | 0.438987 | 18.950771 | 43.169x | 57344 | 6640 | 88.42% |
| longbench_passage_retrieval_en_e | 20260411_longbench_pack6_smoke20 | retrieval_score,none | 0.003846 | 0.003571 | -0.000275 | 1.379307 | 35.262634 | 25.565x | 5120 | 611 | 88.07% |
| longbench_qasper_e | 20260409_longbench_qasper_e_full_r1 | f1,none | 0.103488 | 0.141391 | +0.037903 | 0.617086 | 23.082674 | 37.406x | 57344 | 6878 | 88.01% |
| longbench_repobench_p_e | 20260411_longbench_pack6_smoke20 | code_sim,none | 0.430139 | 0.350078 | -0.080061 | 0.400200 | 14.093124 | 35.215x | 5120 | 638 | 87.54% |
| longbench_trec_e | 20260411_longbench_pack6_smoke20 | classification,none | 0.150000 | 0.200000 | +0.050000 | 1.803934 | 41.187920 | 22.832x | 5120 | 638 | 87.54% |
| longbench_triviaqa_e | 20260411_longbench_pack6_smoke20 | f1,none | 0.271068 | 0.271486 | +0.000418 | 0.547247 | 22.576921 | 41.255x | 5120 | 454 | 91.13% |

## 4) 关键结论（可对外）
- 在已覆盖的 8 个 LongBench 任务上，`fastdllm` 全部实现显著加速，速度提升约 `21.7x ~ 47.6x`。
- NFE 在全部任务上均明显下降，约 `87.5% ~ 91.1%`。
- 质量存在任务差异：
  - `fastdllm` 更优：`qasper_e`、`trec_e`、`triviaqa_e`（其中 `triviaqa_e` 基本持平）。
  - `llada` 更优：`2wikimqa_e`、`gov_report_e`、`hotpotqa_e`、`passage_retrieval_en_e`、`repobench_p_e`。
- 结论整体为：`fastdllm` 在 LongBench 上“速度优势稳定且大幅”，质量为“任务相关的增减权衡”。

## 5) 证据文件（可审计）
- 总汇总（本文件）：`/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/LONG_BENCH_TOTAL_SUMMARY.md`
- 总汇总明细：`/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/LONG_BENCH_TOTAL_SUMMARY.csv`
- 来源汇总：
  - `/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/20260408_longbench_qasper_e_smoke1/summary.md`
  - `/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/20260408_longbench_script_limit20/summary.md`
  - `/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/20260408_longbench_script_smoke1/summary.md`
  - `/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/20260408_longbench_script_smoke5/summary.md`
  - `/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/20260409_longbench_qasper_e_full_r1/summary.md`
  - `/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/20260411_longbench_pack6_smoke20/summary.md`
  - `/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/20260411_longbench_pack6_trec_smoke2/summary.md`
  - `/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/20260411_longbench_pack6_debug_escalated/summary.md`
