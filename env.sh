# Only local inference, offline by default
export QWEN_ROOT="${QWEN_ROOT:-/root/llm_deployment}"
if [[ -f "$QWEN_ROOT/scripts/activate_inference.sh" ]]; then source "$QWEN_ROOT/scripts/activate_inference.sh"; fi
export QWEN_PATH="${QWEN_PATH:-$QWEN_ROOT/models/qwen3.5-4b}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONHASHSEED=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
