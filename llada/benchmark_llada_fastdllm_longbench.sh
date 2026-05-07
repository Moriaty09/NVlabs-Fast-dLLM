#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
HOME_ROOT="$(cd "${REPO_ROOT}/.." && pwd)"
VENV_ACTIVATE="${HOME_ROOT}/Fast-dLLM-env/bin/activate"

MODEL_PATH="${HOME_ROOT}/models/LLaDA-8B-Instruct"
GPU_ID="1"
TASK="longbench_qasper_e"
GEN_LENGTH=256
FAST_STEPS=32
BLOCK_LENGTH=32
THRESHOLD=0.90
DPAD=0
MAX_TRANSFER_RATIO=""
NO_REPEAT_NGRAM_SIZE=""
LIMIT=5
RUN_NAME=""

usage() {
  cat <<'EOF'
Usage: benchmark_llada_fastdllm_longbench.sh [options]

Run LongBench local task with:
  - LLaDA baseline
  - Fast-dLLM (steps/threshold configurable)

Outputs in bench_runs/<run_name>:
  - runs/*
  - summary.csv / summary.md
  - final_report_<candidate>.{md,csv,json}

Options:
  --model PATH          Local model path
  --gpu ID              CUDA device id (default: 1)
  --task NAME           Task name in lm_tasks (default: longbench_qasper_e)
  --gen-length N        Generation length (default: 256)
  --fast-steps N        Fast-dLLM steps (default: 32)
  --block-length N      Block length (default: 32)
  --threshold F         Fast-dLLM threshold (default: 0.90)
  --dpad                Enable DPad Triton attention for Fast-dLLM run
  --max-transfer-ratio F
                       Cap threshold transfers to this fraction per step
  --no-repeat-ngram-size N
                       Suppress threshold transfers that create repeated token n-grams
  --limit N             Number of samples (default: 5)
  --run-name NAME       Optional run directory name
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL_PATH="${2:?missing value}"; shift 2 ;;
    --gpu) GPU_ID="${2:?missing value}"; shift 2 ;;
    --task) TASK="${2:?missing value}"; shift 2 ;;
    --gen-length) GEN_LENGTH="${2:?missing value}"; shift 2 ;;
    --fast-steps) FAST_STEPS="${2:?missing value}"; shift 2 ;;
    --block-length) BLOCK_LENGTH="${2:?missing value}"; shift 2 ;;
    --threshold) THRESHOLD="${2:?missing value}"; shift 2 ;;
    --dpad) DPAD=1; shift ;;
    --max-transfer-ratio) MAX_TRANSFER_RATIO="${2:?missing value}"; shift 2 ;;
    --no-repeat-ngram-size) NO_REPEAT_NGRAM_SIZE="${2:?missing value}"; shift 2 ;;
    --limit) LIMIT="${2:?missing value}"; shift 2 ;;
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

if [[ -z "${RUN_NAME}" ]]; then
  RUN_NAME="$(date +%Y%m%d_%H%M%S)_longbench_${TASK}"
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

threshold_id="${THRESHOLD//./p}"
threshold_id="${threshold_id//-/_neg_}"
CANDIDATE_METHOD="fastdllm_s${FAST_STEPS}_th${threshold_id}"

echo "==== LongBench run: ${RUN_NAME} ===="
echo "Output dir: ${OUT_DIR}"
echo "Task:       ${TASK}"
echo "Model:      ${MODEL_PATH}"
echo "GPU:        ${GPU_ID}"
echo "Limit:      ${LIMIT}"
echo "Candidate:  ${CANDIDATE_METHOD}"
echo "DPad:       ${DPAD}"
echo "Max transfer ratio: ${MAX_TRANSFER_RATIO:-none}"
echo "No repeat ngram size: ${NO_REPEAT_NGRAM_SIZE:-none}"
echo

run_eval() {
  local method="$1"
  local steps="$2"
  local use_fast="$3"
  local run_id="long__${TASK}__${method}"
  local run_dir="${RUNS_DIR}/${run_id}"
  mkdir -p "${run_dir}"

  local model_args
  if [[ "${use_fast}" == "0" ]]; then
    model_args="model_path=${MODEL_PATH},gen_length=${GEN_LENGTH},steps=${steps},block_length=${BLOCK_LENGTH},show_speed=True"
  else
    model_args="model_path=${MODEL_PATH},gen_length=${GEN_LENGTH},steps=${steps},block_length=${BLOCK_LENGTH},use_cache=True,dual_cache=True,threshold=${THRESHOLD},show_speed=True"
    if [[ "${DPAD}" == "1" ]]; then
      model_args="${model_args},dpad=True"
    fi
    if [[ -n "${MAX_TRANSFER_RATIO}" ]]; then
      model_args="${model_args},max_transfer_ratio=${MAX_TRANSFER_RATIO}"
    fi
    if [[ -n "${NO_REPEAT_NGRAM_SIZE}" ]]; then
      model_args="${model_args},no_repeat_ngram_size=${NO_REPEAT_NGRAM_SIZE}"
    fi
  fi

  local -a cmd
  cmd=(
    accelerate launch eval_llada.py
    --include_path "${SCRIPT_DIR}/lm_tasks"
    --tasks "${TASK}"
    --model llada_dist
    --model_args "${model_args}"
    --output_path "${run_dir}/result.json"
    --limit "${LIMIT}"
  )

  {
    echo "{"
    echo "  \"split\": \"long\","
    echo "  \"task\": \"${TASK}\","
    echo "  \"method\": \"${method}\","
    echo "  \"gen_length\": ${GEN_LENGTH},"
    echo "  \"steps\": ${steps},"
    echo "  \"block_length\": ${BLOCK_LENGTH},"
    if [[ "${use_fast}" == "0" ]]; then
      echo "  \"threshold\": null,"
      echo "  \"is_fastdllm\": false"
    else
      echo "  \"threshold\": ${THRESHOLD},"
      echo "  \"dpad\": ${DPAD},"
      if [[ -n "${MAX_TRANSFER_RATIO}" ]]; then
        echo "  \"max_transfer_ratio\": ${MAX_TRANSFER_RATIO},"
      else
        echo "  \"max_transfer_ratio\": null,"
      fi
      if [[ -n "${NO_REPEAT_NGRAM_SIZE}" ]]; then
        echo "  \"no_repeat_ngram_size\": ${NO_REPEAT_NGRAM_SIZE},"
      else
        echo "  \"no_repeat_ngram_size\": null,"
      fi
      echo "  \"is_fastdllm\": true"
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

run_eval "llada" "${GEN_LENGTH}" "0"
run_eval "${CANDIDATE_METHOD}" "${FAST_STEPS}" "1"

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
    order = ["f1", "exact_match,strict-match", "pass@1", "rougeL", "acc"]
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
    peak_allocated = last_float(r"Peak allocated GB:\s*([0-9]+(?:\.[0-9]+)?)")
    peak_reserved = last_float(r"Peak reserved GB:\s*([0-9]+(?:\.[0-9]+)?)")
    return tok_s, nfe, peak_allocated, peak_reserved

for run_dir in runs:
    meta_path = os.path.join(run_dir, "meta.json")
    if not os.path.exists(meta_path):
        continue
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    rc_path = os.path.join(run_dir, "exit_code.txt")
    rc = None
    if os.path.exists(rc_path):
        with open(rc_path, "r", encoding="utf-8") as f:
            txt = f.read().strip()
            if txt:
                try:
                    rc = int(txt)
                except ValueError:
                    rc = None
    status = "ok" if rc == 0 else f"failed({rc})"

    metrics = {}
    result_root = os.path.join(run_dir, "result.json")
    if os.path.isdir(result_root):
        files = glob.glob(os.path.join(result_root, "**", "results_*.json"), recursive=True)
        if files:
            latest = max(files, key=os.path.getmtime)
            with open(latest, "r", encoding="utf-8") as f:
                payload = json.load(f)
            task_metrics = payload.get("results", {}).get(meta["task"], {})
            for k, v in task_metrics.items():
                if isinstance(v, (int, float)) and not k.endswith("_stderr"):
                    metrics[k] = float(v)

    metric_name, metric_val = pick_primary_metric(metrics)
    tok_s = nfe = peak_allocated = peak_reserved = None
    log_path = os.path.join(run_dir, "run.log")
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            tok_s, nfe, peak_allocated, peak_reserved = parse_speed(f.read())

    rows.append({
        "split": meta.get("split", ""),
        "task": meta.get("task", ""),
        "method": meta.get("method", ""),
        "status": status,
        "primary_metric": metric_name if metric_name is not None else "",
        "primary_value": metric_val if metric_val is not None else "",
        "tokens_per_second": tok_s if tok_s is not None else "",
        "total_nfe": nfe if nfe is not None else "",
        "peak_allocated_gb": peak_allocated if peak_allocated is not None else "",
        "peak_reserved_gb": peak_reserved if peak_reserved is not None else "",
    })

rows.sort(key=lambda r: (r["split"], r["task"], r["method"]))

csv_path = os.path.join(out_dir, "summary.csv")
with open(csv_path, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "split",
            "task",
            "method",
            "status",
            "primary_metric",
            "primary_value",
            "tokens_per_second",
            "total_nfe",
            "peak_allocated_gb",
            "peak_reserved_gb",
        ],
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(row)

md_path = os.path.join(out_dir, "summary.md")
with open(md_path, "w", encoding="utf-8") as f:
    f.write("# LLaDA vs Fast-dLLM Benchmark Summary\n\n")
    f.write("| split | task | method | status | quality | tokens/s | total_nfe | peak allocated GB | peak reserved GB |\n")
    f.write("|---|---|---|---|---:|---:|---:|---:|---:|\n")
    for row in rows:
        quality = ""
        if row["primary_metric"] != "" and row["primary_value"] != "":
            quality = f"{row['primary_metric']}={row['primary_value']}"
        f.write(
            f"| {row['split']} | {row['task']} | {row['method']} | {row['status']} | "
            f"{quality} | {row['tokens_per_second']} | {row['total_nfe']} | "
            f"{row['peak_allocated_gb']} | {row['peak_reserved_gb']} |\n"
        )

print(f"wrote {csv_path}")
print(f"wrote {md_path}")
PY

python3 "${SCRIPT_DIR}/build_final_report.py" \
  --run-dir "${OUT_DIR}" \
  --baseline-method "llada" \
  --candidate-method "${CANDIDATE_METHOD}" \
  --out-prefix "final_report_${CANDIDATE_METHOD}"

echo
echo "==== Done ===="
echo "Summary:      ${OUT_DIR}/summary.md"
echo "Final report: ${OUT_DIR}/final_report_${CANDIDATE_METHOD}.md"
