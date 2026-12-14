#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

GPU_ID=""
PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_PATH=""
OUTPUT=""
OUTPUT_DIR="$REPO_ROOT/outputs/rq2/tree-eval"
ACTIVATION="relu"
OPERATOR="auto"
TASK=""
TASK_KWARGS=""
EVAL_DATA_DIR=""
MAX_SEQ_LEN=500
TOTAL_BATCH_SIZE=512
SUB_BATCH_SIZE=64
NUM_RANDOM_TREES=8
TREE_MODES="balanced,random,sequential"
MAX_BUCKET_EXAMPLES=1024
SEED=1
RANGE_EVAL_SEED=1
BUCKET_BY_PADDED_LENGTH=1
BUCKET_BY_PADDED_LENGTH_EXPLICIT=0

usage() {
    echo "Usage: $0 --model-path CHECKPOINT.pkl [--task TASK | --eval-data-dir DIR] [options]"
    echo
    echo "Runs tree-shape evaluation for one saved MLP-LDRU checkpoint."
    echo
    echo "Options:"
    echo "  --gpu GPU_ID                    Set CUDA_VISIBLE_DEVICES."
    echo "  --python PYTHON                 Python executable to use. Default: python"
    echo "  --model-path FILE               Checkpoint pickle file."
    echo "  --output FILE                   Result JSON path."
    echo "  --output-dir DIR                Directory for default output. Default: outputs/rq2/tree-eval"
    echo "  --activation relu|silu          Activation used by the checkpoint. Default: relu"
    echo "  --operator NAME                 auto|MLP|GRC|ElementwiseSum|LinearCat|GatedSum. Default: auto"
    echo "  --task TASK                     Task name for sampled evaluation."
    echo "  --task-kwargs JSON              Task kwargs JSON object."
    echo "  --eval-data-dir DIR             Use pre-generated evaluation data."
    echo "  --max-seq-len N                 Maximum evaluated sequence length. Default: 500"
    echo "  --total-batch-size N            Examples per length. Default: 512"
    echo "  --sub-batch-size N              Evaluation sub-batch size. Default: 64"
    echo "  --num-random-trees N            Random tree samples per length. Default: 8"
    echo "  --tree-modes MODES              Comma-separated tree modes. Default: balanced,random,sequential"
    echo "  --max-bucket-examples N         Max examples per bucketed call. Default: 1024"
    echo "  --seed N                        Random-tree seed. Default: 1"
    echo "  --range-eval-seed N             Sampled-batch seed. Default: 1"
    echo "  --no-bucket-by-padded-length    Disable padded-length batching."
    echo "  -h, --help                      Show this help."
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)
            GPU_ID="$2"
            shift 2
            ;;
        --python)
            PYTHON_BIN="$2"
            shift 2
            ;;
        --model-path)
            MODEL_PATH="$2"
            shift 2
            ;;
        --output)
            OUTPUT="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --activation)
            ACTIVATION="$2"
            shift 2
            ;;
        --operator)
            OPERATOR="$2"
            shift 2
            ;;
        --task)
            TASK="$2"
            shift 2
            ;;
        --task-kwargs)
            TASK_KWARGS="$2"
            shift 2
            ;;
        --eval-data-dir)
            EVAL_DATA_DIR="$2"
            shift 2
            ;;
        --max-seq-len)
            MAX_SEQ_LEN="$2"
            shift 2
            ;;
        --total-batch-size)
            TOTAL_BATCH_SIZE="$2"
            shift 2
            ;;
        --sub-batch-size)
            SUB_BATCH_SIZE="$2"
            shift 2
            ;;
        --num-random-trees)
            NUM_RANDOM_TREES="$2"
            shift 2
            ;;
        --tree-modes)
            TREE_MODES="$2"
            shift 2
            ;;
        --max-bucket-examples)
            MAX_BUCKET_EXAMPLES="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --range-eval-seed)
            RANGE_EVAL_SEED="$2"
            shift 2
            ;;
        --bucket-by-padded-length)
            BUCKET_BY_PADDED_LENGTH=1
            BUCKET_BY_PADDED_LENGTH_EXPLICIT=1
            shift
            ;;
        --no-bucket-by-padded-length)
            BUCKET_BY_PADDED_LENGTH=0
            BUCKET_BY_PADDED_LENGTH_EXPLICIT=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo
            usage
            exit 1
            ;;
    esac
done

if [[ -z "$MODEL_PATH" ]]; then
    echo "Missing required option: --model-path"
    echo
    usage
    exit 1
fi

if [[ -z "$TASK" && -z "$EVAL_DATA_DIR" ]]; then
    echo "Provide --task for sampled evaluation, or --eval-data-dir for pre-generated data."
    echo
    usage
    exit 1
fi

if [[ -n "$EVAL_DATA_DIR" && "$BUCKET_BY_PADDED_LENGTH_EXPLICIT" -eq 0 ]]; then
    BUCKET_BY_PADDED_LENGTH=0
fi
if [[ -n "$EVAL_DATA_DIR" && "$BUCKET_BY_PADDED_LENGTH" -eq 1 ]]; then
    echo "--bucket-by-padded-length is only valid for sampled evaluation without --eval-data-dir."
    exit 1
fi

if [[ -n "$GPU_ID" ]]; then
    export CUDA_VISIBLE_DEVICES="$GPU_ID"
    echo "Using GPU: $GPU_ID"
else
    echo "No GPU specified, using default GPU configuration"
fi

if [[ -z "$OUTPUT" ]]; then
    model_name="$(basename "$MODEL_PATH")"
    model_stem="${model_name%.*}"
    OUTPUT="$OUTPUT_DIR/${model_stem}_tree_eval.json"
fi

cd "$REPO_ROOT"
mkdir -p "$(dirname "$OUTPUT")"

cmd=(
    "$PYTHON_BIN" -m mlp_ldru.eval.run_tree_eval
    --model-path "$MODEL_PATH"
    --activation "$ACTIVATION"
    --operator "$OPERATOR"
    --max-seq-len "$MAX_SEQ_LEN"
    --total-batch-size "$TOTAL_BATCH_SIZE"
    --sub-batch-size "$SUB_BATCH_SIZE"
    --num-random-trees "$NUM_RANDOM_TREES"
    --max-bucket-examples "$MAX_BUCKET_EXAMPLES"
    --seed "$SEED"
    --range-eval-seed "$RANGE_EVAL_SEED"
    --output "$OUTPUT"
)

if [[ -n "$TASK" ]]; then
    cmd+=(--task "$TASK")
fi
if [[ -n "$TASK_KWARGS" ]]; then
    cmd+=(--task-kwargs "$TASK_KWARGS")
fi
if [[ -n "$EVAL_DATA_DIR" ]]; then
    cmd+=(--eval-data-dir "$EVAL_DATA_DIR")
fi
if [[ -n "$TREE_MODES" ]]; then
    cmd+=(--tree-modes "$TREE_MODES")
fi
if [[ "$BUCKET_BY_PADDED_LENGTH" -eq 1 ]]; then
    cmd+=(--bucket-by-padded-length)
fi

echo "Model path: $MODEL_PATH"
echo "Output: $OUTPUT"
"${cmd[@]}"
