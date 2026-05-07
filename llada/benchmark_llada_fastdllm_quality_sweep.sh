#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
HOME_ROOT="$(cd "${REPO_ROOT}/.." && pwd)"
VENV_ACTIVATE="${HOME_ROOT}/Fast-dLLM-env/bin/activate"

MODEL_PATH="${HOME_ROOT}/models/LLaDA-8B-Instruct"
GPU_ID="1"

SHORT_TASKS="gsm8k,humaneval"
LONG_TASKS="scrolls_qasper"
INCLUDE_LONG="0"

GEN_LENGTH_SHORT=256
GEN_LENGTH_LONG=256
BLOCK_LENGTH=32

# Quality-first sweep defaults: more steps + higher thresholds.
FAST_STEPS_LIST="8,16,32,64"
THRESHOLD_LIST="0.90,0.95,0.98"

MODE="quick" # quick | full
LIMIT_SHORT=20
LIMIT_LONG=20

RUN_NAME=""

usage() {
  cat <<'EOF'
Usage: benchmark_llada_fastdllm_quality_sweep.sh [options]

Runs baseline LLaDA once, then sweeps Fast-dLLM variants:
  steps in FAST_STEPS_LIST  x  threshold in THRESHOLD_LIST

Outputs:
  - summary.csv / summary.md
  - final_report_<method>.{md,csv,json} for each Fast-dLLM variant
  - sweep_overview.{md,csv} to compare all variants

Options:
  --model PATH                Local model path
  --gpu ID                    CUDA device id (default: 1)
  --short-tasks CSV           Short tasks (default: gsm8k,humaneval)
  --long-tasks CSV            Long tasks (default: scrolls_qasper)
  --include-long 0|1          Whether to include long tasks (default: 0)
  --gen-length-short N        Gen length for short tasks (default: 256)
  --gen-length-long N         Gen length for long tasks (default: 256)
  --block-length N            Block length (default: 32)
  --fast-steps-list CSV       Fast steps list, e.g. 8,16,32,64
  --threshold-list CSV        Threshold list, e.g. 0.90,0.95,0.98
  --mode MODE                 quick or full (default: quick)
  --limit-short N             Quick mode limit for short tasks (default: 20)
  --limit-long N              Quick mode limit for long tasks (default: 20)
  --run-name NAME             Optional custom run directory name
  -h, --help                  Show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL_PATH="${2:?missing value}"; shift 2 ;;
    --gpu) GPU_ID="${2:?missing value}"; shift 2 ;;
    --short-tasks) SHORT_TASKS="${2:?missing value}"; shift 2 ;;
    --long-tasks) LONG_TASKS="${2:?missing value}"; shift 2 ;;
    --include-long) INCLUDE_LONG="${2:?missing value}"; shift 2 ;;
    --gen-length-short) GEN_LENGTH_SHORT="${2:?missing value}"; shift 2 ;;
    --gen-length-long) GEN_LENGTH_LONG="${2:?missing value}"; shift 2 ;;
    --block-length) BLOCK_LENGTH="${2:?missing value}"; shift 2 ;;
    --fast-steps-list) FAST_STEPS_LIST="${2:?missing value}"; shift 2 ;;
    --threshold-list) THRESHOLD_LIST="${2:?missing value}"; shift 2 ;;
    --mode) MODE="${2:?missing value}"; shift 2 ;;
    --limit-short) LIMIT_SHORT="${2:?missing value}"; shift 2 ;;
    --limit-long) LIMIT_LONG="${2:?missing value}"; shift 2 ;;
    --run-name) RUN_NAME="${2:?missing value}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ ! -f "${VENV_ACTIVATE}" ]]; then
  echo "Missing venv activate script: ${VENV_ACTIVATE}" >&2
  exit 1
fi
if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "Model path not found: ${MODEL_PATH}" >&2
  exit 1
fi
if [[ "${MODE}" != "quick" && "${MODE}" != "full" ]]; then
  echo "Invalid mode: ${MODE}. Use quick or full." >&2
  exit 1
fi
if [[ "${INCLUDE_LONG}" != "0" && "${INCLUDE_LONG}" != "1" ]]; then
  echo "Invalid --include-long: ${INCLUDE_LONG}. Use 0 or 1." >&2
  exit 1
fi

if [[ -z "${RUN_NAME}" ]]; then
  RUN_NAME="$(date +%Y%m%d_%H%M%S)_quality_sweep_${MODE}"
fi
OUT_DIR="${SCRIPT_DIR}/bench_runs/${RUN_NAME}"
RUNS_DIR="${OUT_DIR}/runs"
mkdir -p "${RUNS_DIR}"

STUB_DIR="${OUT_DIR}/vllm_stub"
mkdir -p "${STUB_DIR}/vllm/lora" "${STUB_DIR}/vllm/transformers_utils"
cat > "${STUB_DIR}/vllm/__init__.py" <<'PY'
class LLM:
    pass

class SamplingParams:
    pass
PY
cat > "${STUB_DIR}/vllm/lora/request.py" <<'PY'
class LoRARequest:
    pass
PY
cat > "${STUB_DIR}/vllm/transformers_utils/tokenizer.py" <<'PY'
def get_tokenizer(*args, **kwargs):
    return None
PY

. "${VENV_ACTIVATE}"
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=true
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${STUB_DIR}:${PYTHONPATH:-}"

echo "==== Quality Sweep Run: ${RUN_NAME} ===="
echo "Output dir:      ${OUT_DIR}"
echo "Model:           ${MODEL_PATH}"
echo "GPU:             ${GPU_ID}"
echo "Mode:            ${MODE}"
echo "Short tasks:     ${SHORT_TASKS}"
echo "Long tasks:      ${LONG_TASKS} (include=${INCLUDE_LONG})"
echo "Fast steps list: ${FAST_STEPS_LIST}"
echo "Threshold list:  ${THRESHOLD_LIST}"
echo

to_space_list() {
  local csv="$1"
  echo "${csv}" | tr ',' ' '
}

sanitize_method_id() {
  local steps="$1"
  local threshold="$2"
  local t="${threshold//./p}"
  t="${t//-/_neg_}"
  echo "fastdllm_s${steps}_th${t}"
}

run_eval() {
  local split="$1"
  local task="$2"
  local method="$3"
  local gen_length="$4"
  local steps="$5"
  local threshold="$6"
  local limit="$7"

  local run_id="${split}__${task}__${method}"
  local run_dir="${RUNS_DIR}/${run_id}"
  mkdir -p "${run_dir}"

  local model_args
  if [[ "${method}" == "llada" ]]; then
    model_args="model_path=${MODEL_PATH},gen_length=${gen_length},steps=${steps},block_length=${BLOCK_LENGTH},show_speed=True"
  else
    model_args="model_path=${MODEL_PATH},gen_length=${gen_length},steps=${steps},block_length=${BLOCK_LENGTH},use_cache=True,dual_cache=True,threshold=${threshold},show_speed=True"
  fi

  local -a cmd
  cmd=(accelerate launch eval_llada.py --include_path "${SCRIPT_DIR}/lm_tasks" --tasks "${task}" --model llada_dist --model_args "${model_args}" --output_path "${run_dir}/result.json")
  if [[ "${task}" == "gsm8k" ]]; then
    cmd+=(--num_fewshot 5)
  fi
  if [[ "${task}" == "humaneval" ]]; then
    cmd+=(--confirm_run_unsafe_code --log_samples)
  fi
  if [[ -n "${limit}" ]]; then
    cmd+=(--limit "${limit}")
  fi

  {
    echo "{"
    echo "  \"split\": \"${split}\","
    echo "  \"task\": \"${task}\","
    echo "  \"method\": \"${method}\","
    echo "  \"gen_length\": ${gen_length},"
    echo "  \"steps\": ${steps},"
    echo "  \"block_length\": ${BLOCK_LENGTH},"
    if [[ "${method}" == "llada" ]]; then
      echo "  \"threshold\": null,"
      echo "  \"is_fastdllm\": false,"
      echo "  \"fast_steps\": null"
    else
      echo "  \"threshold\": ${threshold},"
      echo "  \"is_fastdllm\": true,"
      echo "  \"fast_steps\": ${steps}"
    fi
    if [[ -n "${limit}" ]]; then
      echo "  ,\"limit\": ${limit}"
    else
      echo "  ,\"limit\": null"
    fi
    echo "}"
  } > "${run_dir}/meta.json"

  printf '%q ' "${cmd[@]}" > "${run_dir}/command.sh"
  chmod +x "${run_dir}/command.sh"

  echo "---- Running ${run_id} ----"
  set +e
  (
    cd "${SCRIPT_DIR}"
    "${cmd[@]}"
  ) 2>&1 | tee "${run_dir}/run.log"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "${rc}" > "${run_dir}/exit_code.txt"
  if [[ "${rc}" -ne 0 ]]; then
    echo "---- ${run_id} failed (rc=${rc}) ----"
  else
    echo "---- ${run_id} done ----"
  fi
  echo
}

short_limit=""
long_limit=""
if [[ "${MODE}" == "quick" ]]; then
  short_limit="${LIMIT_SHORT}"
  long_limit="${LIMIT_LONG}"
fi

echo "==== Stage 1: baseline ===="
for task in $(to_space_list "${SHORT_TASKS}"); do
  run_eval "short" "${task}" "llada" "${GEN_LENGTH_SHORT}" "${GEN_LENGTH_SHORT}" "0.0" "${short_limit}"
done
if [[ "${INCLUDE_LONG}" == "1" ]]; then
  for task in $(to_space_list "${LONG_TASKS}"); do
    run_eval "long" "${task}" "llada" "${GEN_LENGTH_LONG}" "${GEN_LENGTH_LONG}" "0.0" "${long_limit}"
  done
fi

declare -a FAST_METHODS=()

echo "==== Stage 2: Fast-dLLM sweep ===="
for steps in $(to_space_list "${FAST_STEPS_LIST}"); do
  for threshold in $(to_space_list "${THRESHOLD_LIST}"); do
    method="$(sanitize_method_id "${steps}" "${threshold}")"
    FAST_METHODS+=("${method}")
    echo "== Variant: ${method} (steps=${steps}, threshold=${threshold}) =="
    for task in $(to_space_list "${SHORT_TASKS}"); do
      run_eval "short" "${task}" "${method}" "${GEN_LENGTH_SHORT}" "${steps}" "${threshold}" "${short_limit}"
    done
    if [[ "${INCLUDE_LONG}" == "1" ]]; then
      for task in $(to_space_list "${LONG_TASKS}"); do
        run_eval "long" "${task}" "${method}" "${GEN_LENGTH_LONG}" "${steps}" "${threshold}" "${long_limit}"
      done
    fi
  done
done

python3 - "${OUT_DIR}" <<'PY'
import csv
import glob
import json
import os
import re
import sys

out_dir = sys.argv[1]
runs = sorted(glob.glob(os.path.join(out_dir, "runs", "*")))
rows = []

def pick_primary_metric(metrics):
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
        for k in keys:
            if needle in k:
                return (k, metrics[k])
    k = keys[0]
    return (k, metrics[k])

def parse_speed(log_text):
    def last_float(pattern):
        m = re.findall(pattern, log_text)
        return float(m[-1]) if m else None
    def last_int(pattern):
        m = re.findall(pattern, log_text)
        return int(m[-1]) if m else None
    tok_s = last_float(r"Tokens per second:\s*([0-9]+(?:\.[0-9]+)?)")
    nfe = last_int(r"Total NFE is\s*([0-9]+)")
    total_tokens = last_int(r"Total number of tokens generated:\s*([0-9]+)")
    total_time = last_float(r"Total time taken:\s*([0-9]+(?:\.[0-9]+)?)\s*seconds")
    return tok_s, nfe, total_tokens, total_time

def load_result_payload(result_path):
    if not os.path.exists(result_path):
        return None
    candidate = None
    if os.path.isfile(result_path):
        candidate = result_path
    elif os.path.isdir(result_path):
        matches = glob.glob(os.path.join(result_path, "**", "results_*.json"), recursive=True)
        if not matches:
            matches = glob.glob(os.path.join(result_path, "**", "*.json"), recursive=True)
        if matches:
            candidate = max(matches, key=os.path.getmtime)
    if candidate is None:
        return None
    try:
        with open(candidate, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict):
            return payload
    except Exception:
        return None
    return None

for run_dir in runs:
    meta_path = os.path.join(run_dir, "meta.json")
    log_path = os.path.join(run_dir, "run.log")
    result_path = os.path.join(run_dir, "result.json")
    rc_path = os.path.join(run_dir, "exit_code.txt")

    if not os.path.exists(meta_path):
        continue
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    rc = None
    if os.path.exists(rc_path):
        with open(rc_path, "r", encoding="utf-8") as f:
            rc = int(f.read().strip())

    metrics = {}
    payload = load_result_payload(result_path)
    if payload is not None:
        results = payload.get("results", {})
        task_metrics = results.get(meta["task"])
        if task_metrics is None and len(results) == 1:
            task_metrics = next(iter(results.values()))
        if isinstance(task_metrics, dict):
            for k, v in task_metrics.items():
                if isinstance(v, (int, float)) and not k.endswith("_stderr"):
                    metrics[k] = v

    tok_s = nfe = total_tokens = total_time = None
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        tok_s, nfe, total_tokens, total_time = parse_speed(txt)

    primary_name, primary_val = pick_primary_metric(metrics)
    rows.append({
        "split": meta.get("split"),
        "task": meta.get("task"),
        "method": meta.get("method"),
        "status": "ok" if rc == 0 else f"failed({rc})",
        "primary_metric": primary_name or "",
        "primary_value": "" if primary_val is None else primary_val,
        "tokens_per_second": "" if tok_s is None else tok_s,
        "total_nfe": "" if nfe is None else nfe,
        "total_tokens": "" if total_tokens is None else total_tokens,
        "total_time_sec": "" if total_time is None else total_time,
        "all_metrics_json": json.dumps(metrics, ensure_ascii=False, sort_keys=True),
        "run_dir": run_dir,
    })

rows.sort(key=lambda x: (x["split"], x["task"], x["method"]))

csv_path = os.path.join(out_dir, "summary.csv")
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [
        "split","task","method","status","primary_metric","primary_value","tokens_per_second","total_nfe","total_tokens","total_time_sec","all_metrics_json","run_dir"
    ])
    writer.writeheader()
    if rows:
        writer.writerows(rows)

md_path = os.path.join(out_dir, "summary.md")
with open(md_path, "w", encoding="utf-8") as f:
    f.write("# LLaDA vs Fast-dLLM Quality Sweep Summary\n\n")
    if not rows:
        f.write("No rows found.\n")
    else:
        f.write("| split | task | method | status | quality | tokens/s | total_nfe |\n")
        f.write("|---|---|---|---|---:|---:|---:|\n")
        for r in rows:
            q = ""
            if r["primary_metric"]:
                q = f"{r['primary_metric']}={r['primary_value']}"
            f.write(
                f"| {r['split']} | {r['task']} | {r['method']} | {r['status']} | {q} | {r['tokens_per_second']} | {r['total_nfe']} |\n"
            )

print(f"summary csv: {csv_path}")
print(f"summary md:  {md_path}")
PY

declare -A FAST_METHOD_SET=()
for m in "${FAST_METHODS[@]}"; do
  FAST_METHOD_SET["${m}"]=1
done

echo "==== Stage 3: final reports per variant ===="
for m in "${!FAST_METHOD_SET[@]}"; do
  echo "Generating final report for ${m}"
  python3 "${SCRIPT_DIR}/build_final_report.py" \
    --run-dir "${OUT_DIR}" \
    --summary-csv "${OUT_DIR}/summary.csv" \
    --baseline-method llada \
    --candidate-method "${m}" \
    --out-prefix "final_report_${m}"
done

python3 - "${OUT_DIR}" <<'PY'
import csv
import glob
import json
import os
import sys

out_dir = sys.argv[1]
rows = []
for path in sorted(glob.glob(os.path.join(out_dir, "final_report_fastdllm_*.json"))):
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    method = payload.get("candidate_method", "")
    overall = (payload.get("aggregate") or {}).get("overall") or {}
    row = {
        "method": method,
        "quality_pair_count": overall.get("quality_pair_count"),
        "speed_pair_count": overall.get("speed_pair_count"),
        "mean_quality_delta": overall.get("mean_quality_delta"),
        "mean_speedup_x": overall.get("mean_speedup_x"),
        "geomean_speedup_x": overall.get("geomean_speedup_x"),
        "mean_nfe_reduction_x": overall.get("mean_nfe_reduction_x"),
        "report_json": path,
        "report_md": path.replace(".json", ".md"),
    }
    rows.append(row)

def _key(x):
    q = x.get("mean_quality_delta")
    s = x.get("geomean_speedup_x")
    q = q if isinstance(q, (int, float)) else -10**9
    s = s if isinstance(s, (int, float)) else -10**9
    return (q, s)

rows.sort(key=_key, reverse=True)

csv_path = os.path.join(out_dir, "sweep_overview.csv")
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    fieldnames = [
        "method",
        "quality_pair_count",
        "speed_pair_count",
        "mean_quality_delta",
        "mean_speedup_x",
        "geomean_speedup_x",
        "mean_nfe_reduction_x",
        "report_json",
        "report_md",
    ]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

md_path = os.path.join(out_dir, "sweep_overview.md")
with open(md_path, "w", encoding="utf-8") as f:
    f.write("# Fast-dLLM Sweep Overview\n\n")
    if not rows:
        f.write("No variant reports found.\n")
    else:
        f.write("| method | quality_pairs | speed_pairs | mean_quality_delta | geomean_speedup_x | mean_nfe_reduction_x |\n")
        f.write("|---|---:|---:|---:|---:|---:|\n")
        for r in rows:
            f.write(
                "| {method} | {quality_pair_count} | {speed_pair_count} | {mean_quality_delta} | {geomean_speedup_x} | {mean_nfe_reduction_x} |\n".format(
                    **r
                )
            )
    f.write("\n")
    f.write("Ranking key: mean_quality_delta desc, then geomean_speedup_x desc.\n")

print(f"sweep overview csv: {csv_path}")
print(f"sweep overview md:  {md_path}")
PY

echo "==== Done ===="
echo "Run directory:      ${OUT_DIR}"
echo "Summary:            ${OUT_DIR}/summary.md"
echo "Sweep overview:     ${OUT_DIR}/sweep_overview.md"
echo "Final report files: ${OUT_DIR}/final_report_fastdllm_*.md"
