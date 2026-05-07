#!/usr/bin/env bash
set -euo pipefail

LLADA_DIR="/home/liyuelinxuan/Fast-dLLM/llada"
VENV_ACTIVATE="/home/liyuelinxuan/Fast-dLLM-env/bin/activate"
MODEL_PATH="/home/liyuelinxuan/models/LLaDA-8B-Instruct"
TASK_INCLUDE="/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/lm_tasks_longbench_pack6"
GPU_ID="1"
LIMIT="20"
GEN_LENGTH="256"
FAST_STEPS="32"
BLOCK_LENGTH="32"
THRESHOLD="0.90"
TASKS="longbench_2wikimqa_e,longbench_passage_retrieval_en_e,longbench_triviaqa_e,longbench_gov_report_e,longbench_trec_e,longbench_repobench_p_e"
RUN_NAME=""

usage() {
  cat <<'EOF'
Usage: run_longbench_pack6.sh [options]

Options:
  --tasks CSV       tasks list (default: 6-task pack)
  --limit N         samples per task (default: 20)
  --gpu ID          CUDA device id (default: 1)
  --run-name NAME   output run name
  --help            show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tasks) TASKS="${2:?missing}"; shift 2 ;;
    --limit) LIMIT="${2:?missing}"; shift 2 ;;
    --gpu) GPU_ID="${2:?missing}"; shift 2 ;;
    --run-name) RUN_NAME="${2:?missing}"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "$RUN_NAME" ]]; then
  RUN_NAME="$(date +%Y%m%d_%H%M%S)_longbench_pack6_smoke${LIMIT}"
fi

RUN_DIR="/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/${RUN_NAME}"
RUNS_DIR="$RUN_DIR/runs"
mkdir -p "$RUNS_DIR"

STUB_DIR="$RUN_DIR/vllm_stub"
mkdir -p "$STUB_DIR/vllm/lora" "$STUB_DIR/vllm/transformers_utils"
cat > "$STUB_DIR/vllm/__init__.py" <<'PY'
class LLM:
    pass

class SamplingParams:
    pass
PY
cat > "$STUB_DIR/vllm/lora/request.py" <<'PY'
class LoRARequest:
    pass
PY
cat > "$STUB_DIR/vllm/transformers_utils/tokenizer.py" <<'PY'
def get_tokenizer(*args, **kwargs):
    return None
PY

run_eval() {
  local task="$1"
  local method="$2"
  local model_args="$3"
  local run_id="long__${task}__${method}"
  local run_dir="$RUNS_DIR/$run_id"
  mkdir -p "$run_dir"

  {
    echo "{"
    echo "  \"task\": \"${task}\"," 
    echo "  \"method\": \"${method}\"," 
    echo "  \"limit\": ${LIMIT},"
    echo "  \"gen_length\": ${GEN_LENGTH},"
    if [[ "$method" == "llada" ]]; then
      echo "  \"is_fastdllm\": false"
    else
      echo "  \"is_fastdllm\": true"
    fi
    echo "}"
  } > "$run_dir/meta.json"

  (
    cd "$LLADA_DIR"
    . "$VENV_ACTIVATE"
    export HF_ALLOW_CODE_EVAL=1
    export HF_DATASETS_TRUST_REMOTE_CODE=true
    export CUDA_VISIBLE_DEVICES="$GPU_ID"
    export PYTHONPATH="$STUB_DIR:${PYTHONPATH:-}"

    accelerate launch eval_llada.py \
      --include_path "$TASK_INCLUDE" \
      --tasks "$task" \
      --model llada_dist \
      --model_args "$model_args" \
      --output_path "$run_dir/result.json" \
      --limit "$LIMIT"
  ) 2>&1 | tee "$run_dir/run.log"

  local rc=${PIPESTATUS[0]}
  echo "$rc" > "$run_dir/exit_code.txt"
  return "$rc"
}

echo "RUN_DIR=$RUN_DIR"
echo "TASKS=$TASKS"
echo "LIMIT=$LIMIT GPU=$GPU_ID"

IFS=',' read -r -a TASK_ARR <<< "$TASKS"
for task in "${TASK_ARR[@]}"; do
  echo "==== TASK: $task ===="
  run_eval "$task" "llada" \
    "model_path=${MODEL_PATH},gen_length=${GEN_LENGTH},steps=${GEN_LENGTH},block_length=${BLOCK_LENGTH},show_speed=True" || true

  run_eval "$task" "fastdllm_s32_th0p90" \
    "model_path=${MODEL_PATH},gen_length=${GEN_LENGTH},steps=${FAST_STEPS},block_length=${BLOCK_LENGTH},use_cache=True,dual_cache=True,threshold=${THRESHOLD},show_speed=True" || true

done

python3 - "$RUN_DIR" <<'PY'
import csv
import glob
import json
import os
import re
import sys

run_dir = sys.argv[1]
runs = sorted(glob.glob(os.path.join(run_dir, 'runs', '*')))
rows = []


def parse_speed(text):
    tok = re.findall(r'Tokens per second:\s*([0-9]+(?:\.[0-9]+)?)', text)
    nfe = re.findall(r'Total NFE is\s*([0-9]+)', text)
    tok = float(tok[-1]) if tok else None
    nfe = int(nfe[-1]) if nfe else None
    return tok, nfe


for rd in runs:
    meta_p = os.path.join(rd, 'meta.json')
    if not os.path.exists(meta_p):
        continue
    with open(meta_p, 'r', encoding='utf-8') as f:
        meta = json.load(f)

    rc = None
    rc_p = os.path.join(rd, 'exit_code.txt')
    if os.path.exists(rc_p):
        try:
            rc = int(open(rc_p, 'r', encoding='utf-8').read().strip())
        except Exception:
            rc = None
    status = 'ok' if rc == 0 else f'failed({rc})'

    metric_name = ''
    metric_value = ''
    result_root = os.path.join(rd, 'result.json')
    result_files = glob.glob(os.path.join(result_root, '**', 'results_*.json'), recursive=True)
    if result_files:
        try:
            obj = json.load(open(result_files[-1], 'r', encoding='utf-8'))
            task_metrics = (obj.get('results') or {}).get(meta['task']) or {}
            for k, v in task_metrics.items():
                if 'stderr' in k:
                    continue
                metric_name = k
                metric_value = v
                break
        except Exception:
            pass

    tok = nfe = None
    log_p = os.path.join(rd, 'run.log')
    if os.path.exists(log_p):
        txt = open(log_p, 'r', encoding='utf-8', errors='ignore').read()
        tok, nfe = parse_speed(txt)

    rows.append({
        'task': meta['task'],
        'method': meta['method'],
        'status': status,
        'metric': metric_name,
        'value': metric_value,
        'tokens_per_second': tok,
        'total_nfe': nfe,
    })

rows.sort(key=lambda x: (x['task'], x['method']))

csv_path = os.path.join(run_dir, 'summary.csv')
with open(csv_path, 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=['task','method','status','metric','value','tokens_per_second','total_nfe'])
    w.writeheader()
    for r in rows:
        w.writerow(r)

md_path = os.path.join(run_dir, 'summary.md')
with open(md_path, 'w', encoding='utf-8') as f:
    f.write('# LongBench Pack6 Summary\n\n')
    f.write('| task | method | status | metric | value | tok/s | total_nfe |\n')
    f.write('|---|---|---|---|---:|---:|---:|\n')
    for r in rows:
        f.write(f"| {r['task']} | {r['method']} | {r['status']} | {r['metric']} | {r['value']} | {r['tokens_per_second']} | {r['total_nfe']} |\n")

print('WROTE', csv_path)
print('WROTE', md_path)
PY

echo "DONE: $RUN_DIR"
