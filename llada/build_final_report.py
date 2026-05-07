#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build final benchmark report with quality delta and speedup."
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Benchmark run directory, e.g. bench_runs/20260407_150445_quick",
    )
    parser.add_argument(
        "--summary-csv",
        default=None,
        help="Optional summary CSV path. Defaults to <run-dir>/summary.csv",
    )
    parser.add_argument(
        "--baseline-method",
        default="llada",
        help="Baseline method name (default: llada)",
    )
    parser.add_argument(
        "--candidate-method",
        default="fastdllm",
        help="Candidate method name (default: fastdllm)",
    )
    parser.add_argument(
        "--out-prefix",
        default="final_report",
        help="Output filename prefix in run dir (default: final_report)",
    )
    return parser.parse_args()


def _to_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _to_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def _status_ok(status: Any) -> bool:
    if status is None:
        return False
    return str(status).strip().lower() == "ok"


def _pick_primary_metric(metrics: dict[str, float]) -> tuple[str | None, float | None]:
    if not metrics:
        return (None, None)
    order = [
        "exact_match,strict-match",
        "exact_match,flexible-extract",
        "exact_match",
        "pass@1",
        "acc_norm",
        "acc",
        "f1",
        "rougeL",
        "rouge1",
        "rouge2",
    ]
    keys = list(metrics.keys())
    for needle in order:
        for key in keys:
            if needle in key:
                return (key, metrics[key])
    key = keys[0]
    return (key, metrics[key])


def _parse_speed(log_text: str) -> tuple[float | None, int | None, int | None, float | None, float | None, float | None]:
    def last_float(pattern: str) -> float | None:
        matches = re.findall(pattern, log_text)
        return float(matches[-1]) if matches else None

    def last_int(pattern: str) -> int | None:
        matches = re.findall(pattern, log_text)
        return int(matches[-1]) if matches else None

    tok_s = last_float(r"Tokens per second:\s*([0-9]+(?:\.[0-9]+)?)")
    nfe = last_int(r"Total NFE is\s*([0-9]+)")
    total_tokens = last_int(r"Total number of tokens generated:\s*([0-9]+)")
    total_time = last_float(r"Total time taken:\s*([0-9]+(?:\.[0-9]+)?)\s*seconds")
    peak_allocated = last_float(r"Peak allocated GB:\s*([0-9]+(?:\.[0-9]+)?)")
    peak_reserved = last_float(r"Peak reserved GB:\s*([0-9]+(?:\.[0-9]+)?)")
    return tok_s, nfe, total_tokens, total_time, peak_allocated, peak_reserved


def _rows_from_summary_csv(summary_csv: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with summary_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def _load_result_payload(result_path: Path) -> dict[str, Any] | None:
    if not result_path.exists():
        return None
    candidate: Path | None = None
    if result_path.is_file():
        candidate = result_path
    elif result_path.is_dir():
        results_files = list(result_path.rglob("results_*.json"))
        if not results_files:
            results_files = list(result_path.rglob("*.json"))
        if results_files:
            candidate = max(results_files, key=lambda p: p.stat().st_mtime)
    if candidate is None:
        return None
    try:
        with candidate.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else None
    except (json.JSONDecodeError, OSError):
        return None


def _rows_from_runs(run_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    run_paths = sorted(glob.glob(str(run_dir / "runs" / "*")))

    for run_path in run_paths:
        current = Path(run_path)
        meta_path = current / "meta.json"
        if not meta_path.exists():
            continue

        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)

        rc = None
        rc_path = current / "exit_code.txt"
        if rc_path.exists():
            try:
                rc = int(rc_path.read_text(encoding="utf-8").strip())
            except ValueError:
                rc = None

        metrics: dict[str, float] = {}
        result_path = current / "result.json"
        payload = _load_result_payload(result_path)
        if payload is not None:
            results = payload.get("results", {})
            task_metrics = results.get(meta.get("task"))
            if task_metrics is None and len(results) == 1:
                task_metrics = next(iter(results.values()))
            if isinstance(task_metrics, dict):
                for key, val in task_metrics.items():
                    if isinstance(val, (int, float)) and not key.endswith("_stderr"):
                        metrics[key] = float(val)

        tok_s = nfe = total_tokens = total_time = peak_allocated = peak_reserved = None
        log_path = current / "run.log"
        if log_path.exists():
            txt = log_path.read_text(encoding="utf-8", errors="ignore")
            tok_s, nfe, total_tokens, total_time, peak_allocated, peak_reserved = _parse_speed(txt)

        primary_name, primary_val = _pick_primary_metric(metrics)
        rows.append(
            {
                "split": meta.get("split", ""),
                "task": meta.get("task", ""),
                "method": meta.get("method", ""),
                "status": "ok" if rc == 0 else f"failed({rc})",
                "primary_metric": primary_name or "",
                "primary_value": "" if primary_val is None else primary_val,
                "tokens_per_second": "" if tok_s is None else tok_s,
                "total_nfe": "" if nfe is None else nfe,
                "total_tokens": "" if total_tokens is None else total_tokens,
                "total_time_sec": "" if total_time is None else total_time,
                "peak_allocated_gb": "" if peak_allocated is None else peak_allocated,
                "peak_reserved_gb": "" if peak_reserved is None else peak_reserved,
                "all_metrics_json": json.dumps(metrics, ensure_ascii=False, sort_keys=True),
                "run_dir": str(current),
            }
        )

    rows.sort(key=lambda row: (str(row.get("split", "")), str(row.get("task", "")), str(row.get("method", ""))))
    return rows


def _build_comparisons(
    rows: list[dict[str, Any]],
    baseline_method: str,
    candidate_method: str,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        split = str(row.get("split", ""))
        task = str(row.get("task", ""))
        method = str(row.get("method", ""))
        if split and task and method:
            grouped[(split, task)][method] = row

    comparisons: list[dict[str, Any]] = []
    for (split, task), method_rows in sorted(grouped.items()):
        baseline = method_rows.get(baseline_method)
        candidate = method_rows.get(candidate_method)

        baseline_status = str((baseline or {}).get("status", "missing"))
        candidate_status = str((candidate or {}).get("status", "missing"))

        baseline_metric = str((baseline or {}).get("primary_metric", ""))
        candidate_metric = str((candidate or {}).get("primary_metric", ""))
        metric_name = candidate_metric or baseline_metric

        baseline_quality = _to_float((baseline or {}).get("primary_value"))
        candidate_quality = _to_float((candidate or {}).get("primary_value"))
        baseline_tps = _to_float((baseline or {}).get("tokens_per_second"))
        candidate_tps = _to_float((candidate or {}).get("tokens_per_second"))
        baseline_nfe = _to_int((baseline or {}).get("total_nfe"))
        candidate_nfe = _to_int((candidate or {}).get("total_nfe"))

        quality_delta = None
        can_compare_quality = (
            baseline is not None
            and candidate is not None
            and _status_ok(baseline_status)
            and _status_ok(candidate_status)
            and baseline_quality is not None
            and candidate_quality is not None
            and baseline_metric == candidate_metric
        )
        if can_compare_quality:
            quality_delta = candidate_quality - baseline_quality

        speedup_x = None
        can_compare_speed = (
            baseline is not None
            and candidate is not None
            and _status_ok(baseline_status)
            and _status_ok(candidate_status)
            and baseline_tps is not None
            and candidate_tps is not None
            and baseline_tps > 0
        )
        if can_compare_speed:
            speedup_x = candidate_tps / baseline_tps

        nfe_reduction_x = None
        if (
            baseline is not None
            and candidate is not None
            and _status_ok(baseline_status)
            and _status_ok(candidate_status)
            and baseline_nfe is not None
            and candidate_nfe is not None
            and candidate_nfe > 0
        ):
            nfe_reduction_x = baseline_nfe / candidate_nfe

        if baseline is None and candidate is None:
            pair_status = "missing_both"
        elif baseline is None:
            pair_status = "missing_baseline"
        elif candidate is None:
            pair_status = "missing_candidate"
        elif _status_ok(baseline_status) and _status_ok(candidate_status):
            pair_status = "ok"
        else:
            pair_status = "incomplete"

        comparisons.append(
            {
                "split": split,
                "task": task,
                "metric": metric_name,
                "baseline_method": baseline_method,
                "candidate_method": candidate_method,
                "baseline_status": baseline_status,
                "candidate_status": candidate_status,
                "pair_status": pair_status,
                "baseline_quality": baseline_quality,
                "candidate_quality": candidate_quality,
                "quality_delta": quality_delta,
                "baseline_tokens_per_second": baseline_tps,
                "candidate_tokens_per_second": candidate_tps,
                "speedup_x": speedup_x,
                "baseline_total_nfe": baseline_nfe,
                "candidate_total_nfe": candidate_nfe,
                "nfe_reduction_x": nfe_reduction_x,
                "baseline_run_dir": str((baseline or {}).get("run_dir", "")),
                "candidate_run_dir": str((candidate or {}).get("run_dir", "")),
            }
        )

    return comparisons


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _geomean(values: list[float]) -> float | None:
    if not values:
        return None
    if any(v <= 0 for v in values):
        return None
    return math.exp(sum(math.log(v) for v in values) / len(values))


def _summarize_scope(comparisons: list[dict[str, Any]]) -> dict[str, Any]:
    quality_values = [x["quality_delta"] for x in comparisons if x.get("quality_delta") is not None]
    speedup_values = [x["speedup_x"] for x in comparisons if x.get("speedup_x") is not None]
    nfe_values = [x["nfe_reduction_x"] for x in comparisons if x.get("nfe_reduction_x") is not None]
    return {
        "pair_count": len(comparisons),
        "quality_pair_count": len(quality_values),
        "speed_pair_count": len(speedup_values),
        "nfe_pair_count": len(nfe_values),
        "mean_quality_delta": _mean(quality_values),
        "mean_speedup_x": _mean(speedup_values),
        "geomean_speedup_x": _geomean(speedup_values),
        "mean_nfe_reduction_x": _mean(nfe_values),
    }


def _build_aggregate(comparisons: list[dict[str, Any]]) -> dict[str, Any]:
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in comparisons:
        by_split[row["split"]].append(row)
    return {
        "overall": _summarize_scope(comparisons),
        "by_split": {split: _summarize_scope(rows) for split, rows in sorted(by_split.items())},
    }


def _fmt(value: float | int | None, ndigits: int = 6, signed: bool = False) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, int):
        return str(value)
    if signed:
        return f"{value:+.{ndigits}f}"
    return f"{value:.{ndigits}f}"


def _write_comparison_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "split",
        "task",
        "metric",
        "baseline_method",
        "candidate_method",
        "baseline_status",
        "candidate_status",
        "pair_status",
        "baseline_quality",
        "candidate_quality",
        "quality_delta",
        "baseline_tokens_per_second",
        "candidate_tokens_per_second",
        "speedup_x",
        "baseline_total_nfe",
        "candidate_total_nfe",
        "nfe_reduction_x",
        "baseline_run_dir",
        "candidate_run_dir",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_markdown(
    path: Path,
    run_dir: Path,
    source_csv: Path | None,
    baseline_method: str,
    candidate_method: str,
    comparisons: list[dict[str, Any]],
    aggregate: dict[str, Any],
) -> None:
    lines: list[str] = []
    lines.append("# 最终基准报告")
    lines.append("")
    lines.append(f"- Run 目录: `{run_dir}`")
    lines.append(f"- 基线方法: `{baseline_method}`")
    lines.append(f"- 对比方法: `{candidate_method}`")
    if source_csv is not None:
        lines.append(f"- 来源 summary CSV: `{source_csv}`")
    lines.append("")
    lines.append("## 逐任务对比")
    lines.append("")
    lines.append(
        "| 数据分组 | 任务 | 指标 | 基线质量 | 对比质量 | 质量差值(candidate-baseline) | 基线速度(tokens/s) | 对比速度(tokens/s) | 速度提升倍数 | 对比状态 |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---|")
    if comparisons:
        for row in comparisons:
            lines.append(
                "| {split} | {task} | {metric} | {bq} | {cq} | {dq} | {bt} | {ct} | {sx} | {st} |".format(
                    split=row["split"],
                    task=row["task"],
                    metric=row["metric"] or "N/A",
                    bq=_fmt(row.get("baseline_quality"), ndigits=6),
                    cq=_fmt(row.get("candidate_quality"), ndigits=6),
                    dq=_fmt(row.get("quality_delta"), ndigits=6, signed=True),
                    bt=_fmt(row.get("baseline_tokens_per_second"), ndigits=3),
                    ct=_fmt(row.get("candidate_tokens_per_second"), ndigits=3),
                    sx=_fmt(row.get("speedup_x"), ndigits=3),
                    st=row["pair_status"],
                )
            )
    else:
        lines.append("| N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | no_pairs |")
    lines.append("")
    lines.append("## 聚合统计")
    lines.append("")
    lines.append(
        "| 范围 | 可配对任务数 | 质量可比数 | 平均质量差值 | 速度可比数 | 平均速度提升倍数 | 速度提升几何均值 | NFE可比数 | 平均NFE下降倍数 |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    overall = aggregate.get("overall", {})
    lines.append(
        "| overall(总体) | {pc} | {qc} | {qd} | {sc} | {ms} | {gs} | {nc} | {mn} |".format(
            pc=overall.get("pair_count", 0),
            qc=overall.get("quality_pair_count", 0),
            qd=_fmt(overall.get("mean_quality_delta"), ndigits=6, signed=True),
            sc=overall.get("speed_pair_count", 0),
            ms=_fmt(overall.get("mean_speedup_x"), ndigits=3),
            gs=_fmt(overall.get("geomean_speedup_x"), ndigits=3),
            nc=overall.get("nfe_pair_count", 0),
            mn=_fmt(overall.get("mean_nfe_reduction_x"), ndigits=3),
        )
    )
    for split, item in aggregate.get("by_split", {}).items():
        lines.append(
            "| {scope} | {pc} | {qc} | {qd} | {sc} | {ms} | {gs} | {nc} | {mn} |".format(
                scope=split,
                pc=item.get("pair_count", 0),
                qc=item.get("quality_pair_count", 0),
                qd=_fmt(item.get("mean_quality_delta"), ndigits=6, signed=True),
                sc=item.get("speed_pair_count", 0),
                ms=_fmt(item.get("mean_speedup_x"), ndigits=3),
                gs=_fmt(item.get("geomean_speedup_x"), ndigits=3),
                nc=item.get("nfe_pair_count", 0),
                mn=_fmt(item.get("mean_nfe_reduction_x"), ndigits=3),
            )
        )
    lines.append("")
    lines.append(f"生成时间: `{datetime.now(timezone.utc).isoformat()}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()

    run_dir = Path(args.run_dir).resolve()
    if not run_dir.exists():
        raise SystemExit(f"run dir not found: {run_dir}")

    summary_csv = Path(args.summary_csv).resolve() if args.summary_csv else (run_dir / "summary.csv")
    source_csv: Path | None = None
    if summary_csv.exists():
        rows = _rows_from_summary_csv(summary_csv)
        source_csv = summary_csv
    else:
        rows = _rows_from_runs(run_dir)

    comparisons = _build_comparisons(rows, args.baseline_method, args.candidate_method)
    aggregate = _build_aggregate(comparisons)

    out_json = run_dir / f"{args.out_prefix}.json"
    out_md = run_dir / f"{args.out_prefix}.md"
    out_csv = run_dir / f"{args.out_prefix}.csv"

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "source_summary_csv": str(source_csv) if source_csv else None,
        "baseline_method": args.baseline_method,
        "candidate_method": args.candidate_method,
        "comparisons": comparisons,
        "aggregate": aggregate,
    }

    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_comparison_csv(out_csv, comparisons)
    _write_markdown(
        path=out_md,
        run_dir=run_dir,
        source_csv=source_csv,
        baseline_method=args.baseline_method,
        candidate_method=args.candidate_method,
        comparisons=comparisons,
        aggregate=aggregate,
    )

    print(f"input_rows={len(rows)}")
    print(f"comparison_rows={len(comparisons)}")
    print(f"final_report_json={out_json}")
    print(f"final_report_csv={out_csv}")
    print(f"final_report_md={out_md}")


if __name__ == "__main__":
    main()
