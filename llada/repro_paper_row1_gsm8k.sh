#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
HOME_ROOT="$(cd "${REPO_ROOT}/.." && pwd)"
VENV_ACTIVATE="${HOME_ROOT}/Fast-dLLM-env/bin/activate"

MODEL_PATH="${HOME_ROOT}/models/LLaDA-8B-Instruct"
GPU_ID="1"
TASK="gsm8k"
NUM_FEWSHOT="5"
GEN_LENGTH="256"
BLOCK_LENGTH="32"
THRESHOLD="0.9"
LIMIT=""
RUN_NAME=""

usage() {
  cat <<'EOF'
Usage: repro_paper_row1_gsm8k.sh [options]

Reproduces paper-style GSM8K-256 row settings aligned with issue clarifications:
  1) LLaDA baseline:                steps=256
  2) +Cache:                        use_cache=True, steps=256
  3) +Parallel:                     threshold=0.9, steps=8
  4) +Cache+Parallel (Fast-dLLM):   use_cache=True, dual_cache=True, threshold=0.9, steps=256

Options:
  --model PATH        Local model path (default: /home/liyuelinxuan/models/LLaDA-8B-Instruct)
  --gpu ID            CUDA device id (default: 1)
  --limit N           Optional lm-eval limit for quick validation
  --run-name NAME     Optional run directory name
  -h, --help          Show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL_PATH="${2:?missing value}"; shift 2 ;;
    --gpu) GPU_ID="${2:?missing value}"; shift 2 ;;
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
  RUN_NAME="$(date +%Y%m%d_%H%M%S)_paper_row1_gsm8k"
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

STEPS_PARALLEL=$((GEN_LENGTH / BLOCK_LENGTH))
if [[ "${STEPS_PARALLEL}" -lt 1 ]]; then
  STEPS_PARALLEL=1
fi

. "${VENV_ACTIVATE}"
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=true
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${STUB_DIR}:${PYTHONPATH:-}"

echo "==== Repro run: ${RUN_NAME} ===="
echo "Output dir:  ${OUT_DIR}"
echo "Model:       ${MODEL_PATH}"
echo "GPU:         ${GPU_ID}"
echo "Task:        ${TASK} (fewshot=${NUM_FEWSHOT})"
echo "Gen length:  ${GEN_LENGTH}"
echo "Block size:  ${BLOCK_LENGTH}"
echo "Threshold:   ${THRESHOLD}"
if [[ -n "${LIMIT}" ]]; then
  echo "Limit:       ${LIMIT}"
else
  echo "Limit:       full dataset"
fi
echo

run_case() {
  local name="$1"
  local steps="$2"
  local model_args="$3"
  local run_dir="${RUNS_DIR}/${name}"
  mkdir -p "${run_dir}"

  local -a cmd
  cmd=(accelerate launch eval_llada.py --tasks "${TASK}" --num_fewshot "${NUM_FEWSHOT}" --confirm_run_unsafe_code --model llada_dist --model_args "${model_args}" --output_path "${run_dir}/result.json")
  if [[ -n "${LIMIT}" ]]; then
    cmd+=(--limit "${LIMIT}")
  fi

  cat > "${run_dir}/meta.json" <<EOF
{
  "task": "${TASK}",
  "method": "${name}",
  "gen_length": ${GEN_LENGTH},
  "steps": ${steps},
  "block_length": ${BLOCK_LENGTH},
  "threshold": ${THRESHOLD},
  "limit": ${LIMIT:-null}
}
EOF

  printf '%q ' "${cmd[@]}" > "${run_dir}/command.sh"
  chmod +x "${run_dir}/command.sh"

  echo "---- Running ${name} ----"
  set +e
  (
    cd "${SCRIPT_DIR}"
    "${cmd[@]}"
  ) 2>&1 | tee "${run_dir}/run.log"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "${rc}" > "${run_dir}/exit_code.txt"
  if [[ "${rc}" -ne 0 ]]; then
    echo "---- ${name} failed (rc=${rc}) ----"
  else
    echo "---- ${name} done ----"
  fi
  echo
}

run_case \
  "01_llada_baseline" \
  "${GEN_LENGTH}" \
  "model_path=${MODEL_PATH},gen_length=${GEN_LENGTH},steps=${GEN_LENGTH},block_length=${BLOCK_LENGTH},show_speed=True"

run_case \
  "02_cache_only" \
  "${GEN_LENGTH}" \
  "model_path=${MODEL_PATH},gen_length=${GEN_LENGTH},steps=${GEN_LENGTH},block_length=${BLOCK_LENGTH},use_cache=True,show_speed=True"

run_case \
  "03_parallel_only" \
  "${STEPS_PARALLEL}" \
  "model_path=${MODEL_PATH},gen_length=${GEN_LENGTH},steps=${STEPS_PARALLEL},block_length=${BLOCK_LENGTH},threshold=${THRESHOLD},show_speed=True"

run_case \
  "04_fastdllm_cache_parallel" \
  "${GEN_LENGTH}" \
  "model_path=${MODEL_PATH},gen_length=${GEN_LENGTH},steps=${GEN_LENGTH},block_length=${BLOCK_LENGTH},use_cache=True,dual_cache=True,threshold=${THRESHOLD},show_speed=True"

python3 - "${OUT_DIR}" <<'PY'
import csv
import glob
import json
import os
import re
import sys

out_dir = sys.argv[1]
runs_dir = os.path.join(out_dir, "runs")
run_dirs = sorted(glob.glob(os.path.join(runs_dir, "*")))
rows = []

def parse_speed(log_text):
    def last_float(pattern):
        m = re.findall(pattern, log_text)
        return float(m[-1]) if m else None
    def last_int(pattern):
        m = re.findall(pattern, log_text)
        return int(m[-1]) if m else None
    return (
        last_float(r"Tokens per second:\s*([0-9]+(?:\.[0-9]+)?)"),
        last_int(r"Total NFE is\s*([0-9]+)"),
        last_float(r"Total time taken:\s*([0-9]+(?:\.[0-9]+)?)\s*seconds"),
    )

def load_result_payload(path):
    if os.path.isfile(path):
        candidate = path
    elif os.path.isdir(path):
        matches = glob.glob(os.path.join(path, "**", "results_*.json"), recursive=True)
        if not matches:
            matches = glob.glob(os.path.join(path, "**", "*.json"), recursive=True)
        candidate = max(matches, key=os.path.getmtime) if matches else None
    else:
        candidate = None
    if candidate is None:
        return None
    try:
        with open(candidate, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None

def pick_metric(metrics):
    for key in ("exact_match,strict-match", "exact_match,flexible-extract", "exact_match"):
        if key in metrics and isinstance(metrics[key], (int, float)):
            return key, float(metrics[key])
    for key, value in metrics.items():
        if isinstance(value, (int, float)) and not key.endswith("_stderr"):
            return key, float(value)
    return None, None

for run_dir in run_dirs:
    name = os.path.basename(run_dir)
    rc_path = os.path.join(run_dir, "exit_code.txt")
    log_path = os.path.join(run_dir, "run.log")
    result_path = os.path.join(run_dir, "result.json")

    rc = None
    if os.path.exists(rc_path):
        with open(rc_path, "r", encoding="utf-8") as f:
            rc = int(f.read().strip())

    metric_name = None
    metric_value = None
    payload = load_result_payload(result_path)
    if payload:
        results = payload.get("results", {})
        task_metrics = results.get("gsm8k")
        if task_metrics is None and len(results) == 1:
            task_metrics = next(iter(results.values()))
        if isinstance(task_metrics, dict):
            metric_name, metric_value = pick_metric(task_metrics)

    tok_s = nfe = total_time = None
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        tok_s, nfe, total_time = parse_speed(txt)

    rows.append({
        "method": name,
        "status": "ok" if rc == 0 else f"failed({rc})",
        "metric_name": metric_name,
        "metric_value": metric_value,
        "tokens_per_second": tok_s,
        "nfe": nfe,
        "total_time_s": total_time,
        "run_dir": run_dir,
    })

csv_path = os.path.join(out_dir, "summary.csv")
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "method",
            "status",
            "metric_name",
            "metric_value",
            "tokens_per_second",
            "nfe",
            "total_time_s",
            "run_dir",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)

md_path = os.path.join(out_dir, "summary.md")
with open(md_path, "w", encoding="utf-8") as f:
    f.write("# Paper-Setting Repro (GSM8K-256)\n\n")
    f.write("| method | status | metric | value | tok/s | nfe | total_time_s |\n")
    f.write("|---|---|---|---:|---:|---:|---:|\n")
    for r in rows:
        val = "" if r["metric_value"] is None else f"{r['metric_value']:.4f}"
        tok = "" if r["tokens_per_second"] is None else f"{r['tokens_per_second']:.4f}"
        nfe = "" if r["nfe"] is None else str(r["nfe"])
        tt = "" if r["total_time_s"] is None else f"{r['total_time_s']:.2f}"
        metric = r["metric_name"] or ""
        f.write(f"| {r['method']} | {r['status']} | {metric} | {val} | {tok} | {nfe} | {tt} |\n")

print(f"Wrote: {csv_path}")
print(f"Wrote: {md_path}")
PY

echo "Done. Summary:"
echo "  ${OUT_DIR}/summary.md"
echo "  ${OUT_DIR}/summary.csv"
