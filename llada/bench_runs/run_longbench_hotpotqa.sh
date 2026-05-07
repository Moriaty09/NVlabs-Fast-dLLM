#!/usr/bin/env bash
set -euo pipefail

LLADA_DIR="/home/liyuelinxuan/Fast-dLLM/llada"
VENV_ACTIVATE="/home/liyuelinxuan/Fast-dLLM-env/bin/activate"
MODEL_PATH="/home/liyuelinxuan/models/LLaDA-8B-Instruct"
TASK_INCLUDE="/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/lm_tasks_longbench_hotpotqa"
TASK_NAME="longbench_hotpotqa_e"
GPU_ID="1"
LIMIT="224"
GEN_LENGTH="256"
FAST_STEPS="32"
BLOCK_LENGTH="32"
THRESHOLD="0.90"
RUN_NAME=""

usage() {
  cat <<'EOF'
Usage: run_longbench_hotpotqa.sh [options]

Options:
  --limit N         number of samples (default: 224)
  --gpu ID          CUDA device id (default: 1)
  --run-name NAME   output directory name (optional)
  --help            show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --limit) LIMIT="${2:?missing}"; shift 2 ;;
    --gpu) GPU_ID="${2:?missing}"; shift 2 ;;
    --run-name) RUN_NAME="${2:?missing}"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ -z "$RUN_NAME" ]]; then
  RUN_NAME="$(date +%Y%m%d_%H%M%S)_longbench_hotpotqa_e_full"
fi

RUN_DIR="/home/liyuelinxuan/Fast-dLLM/llada/bench_runs/${RUN_NAME}"
mkdir -p "$RUN_DIR/runs"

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
  local method="$1"
  local model_args="$2"
  local out="$RUN_DIR/runs/long__${TASK_NAME}__${method}"
  mkdir -p "$out"

  (
    cd "$LLADA_DIR"
    . "$VENV_ACTIVATE"
    export HF_ALLOW_CODE_EVAL=1
    export HF_DATASETS_TRUST_REMOTE_CODE=true
    export CUDA_VISIBLE_DEVICES="$GPU_ID"
    export PYTHONPATH="$STUB_DIR:${PYTHONPATH:-}"

    accelerate launch eval_llada.py \
      --include_path "$TASK_INCLUDE" \
      --tasks "$TASK_NAME" \
      --model llada_dist \
      --model_args "$model_args" \
      --output_path "$out/result.json" \
      --limit "$LIMIT"
  ) 2>&1 | tee "$out/run.log"
}

echo "RUN_DIR=$RUN_DIR"
echo "TASK=$TASK_NAME LIMIT=$LIMIT GPU=$GPU_ID"

run_eval "llada" \
  "model_path=${MODEL_PATH},gen_length=${GEN_LENGTH},steps=${GEN_LENGTH},block_length=${BLOCK_LENGTH},show_speed=True"

run_eval "fastdllm_s32_th0p90" \
  "model_path=${MODEL_PATH},gen_length=${GEN_LENGTH},steps=${FAST_STEPS},block_length=${BLOCK_LENGTH},use_cache=True,dual_cache=True,threshold=${THRESHOLD},show_speed=True"

echo "DONE: $RUN_DIR"
