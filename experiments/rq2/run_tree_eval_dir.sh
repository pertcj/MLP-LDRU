#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

GPU_ID=""
PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_DIR="$REPO_ROOT/models/mlp-ldru"
OUTPUT_DIR="$REPO_ROOT/outputs/rq2/tree-eval"
ACTIVATION="relu"
PATTERN="*.pkl"
OPERATOR="auto"
TASK=""
TASK_KWARGS=""
MAX_SEQ_LEN=500
TOTAL_BATCH_SIZE=512
SUB_BATCH_SIZE=64
NUM_RANDOM_TREES=8
TREE_MODES="balanced,random,sequential"
MAX_BUCKET_EXAMPLES=1024
SEED=1
RANGE_EVAL_SEED=1
LIMIT=""
MAX_WORKERS=4
OVERWRITE=0
FAIL_FAST=1
BUCKET_BY_PADDED_LENGTH=1

usage() {
    echo "Usage: $0 [options]"
    echo
    echo "Runs tree-shape evaluation over a directory of saved MLP-LDRU checkpoints."
    echo
    echo "Options:"
    echo "  --gpu GPU_ID                    Set CUDA_VISIBLE_DEVICES."
    echo "  --python PYTHON                 Python executable to use. Default: python"
    echo "  --model-dir DIR                 Checkpoint directory. Default: models/"
    echo "  --output-dir DIR                Result directory. Default: outputs/rq2/tree-eval"
    echo "  --activation relu|silu          Activation used by checkpoints. Default: relu"
    echo "  --pattern GLOB                  Checkpoint glob. Default: *.pkl"
    echo "  --operator NAME                 auto|MLP|GRC|ElementwiseSum|LinearCat|GatedSum. Default: auto"
    echo "  --task TASK                     Override task inference from checkpoint names."
    echo "  --task-kwargs JSON              Task kwargs JSON object."
    echo "  --max-seq-len N                 Maximum evaluated sequence length. Default: 500"
    echo "  --total-batch-size N            Examples per length. Default: 512"
    echo "  --sub-batch-size N              Evaluation sub-batch size. Default: 64"
    echo "  --num-random-trees N            Random tree samples per length. Default: 8"
    echo "  --tree-modes MODES              Comma-separated tree modes. Default: balanced,random,sequential"
    echo "  --max-bucket-examples N         Max examples per bucketed call. Default: 1024"
    echo "  --seed N                        Random-tree seed. Default: 1"
    echo "  --range-eval-seed N             Sampled-batch seed. Default: 1"
    echo "  --limit N                       Evaluate only the first N matching checkpoints."
    echo "  --max-workers N                 Parallel checkpoint workers. Default: 4"
    echo "  --overwrite                     Recompute existing results."
    echo "  --no-fail-fast                  Continue after checkpoint failures."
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
        --model-dir)
            MODEL_DIR="$2"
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
        --pattern)
            PATTERN="$2"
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
        --limit)
            LIMIT="$2"
            shift 2
            ;;
        --max-workers)
            MAX_WORKERS="$2"
            shift 2
            ;;
        --overwrite)
            OVERWRITE=1
            shift
            ;;
        --fail-fast)
            FAIL_FAST=1
            shift
            ;;
        --no-fail-fast)
            FAIL_FAST=0
            shift
            ;;
        --bucket-by-padded-length)
            BUCKET_BY_PADDED_LENGTH=1
            shift
            ;;
        --no-bucket-by-padded-length)
            BUCKET_BY_PADDED_LENGTH=0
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

if [[ -n "$GPU_ID" ]]; then
    export CUDA_VISIBLE_DEVICES="$GPU_ID"
    echo "Using GPU: $GPU_ID"
else
    echo "No GPU specified, using default GPU configuration"
fi

cd "$REPO_ROOT"
mkdir -p "$OUTPUT_DIR"

cmd=(
    "$PYTHON_BIN" -m mlp_ldru.eval.run_tree_eval_dir
    --model-dir "$MODEL_DIR"
    --output-dir "$OUTPUT_DIR"
    --activation "$ACTIVATION"
    --pattern "$PATTERN"
    --operator "$OPERATOR"
    --max-seq-len "$MAX_SEQ_LEN"
    --total-batch-size "$TOTAL_BATCH_SIZE"
    --sub-batch-size "$SUB_BATCH_SIZE"
    --num-random-trees "$NUM_RANDOM_TREES"
    --max-bucket-examples "$MAX_BUCKET_EXAMPLES"
    --seed "$SEED"
    --range-eval-seed "$RANGE_EVAL_SEED"
    --max-workers "$MAX_WORKERS"
)

if [[ -n "$TASK" ]]; then
    cmd+=(--task "$TASK")
fi
if [[ -n "$TASK_KWARGS" ]]; then
    cmd+=(--task-kwargs "$TASK_KWARGS")
fi
if [[ -n "$TREE_MODES" ]]; then
    cmd+=(--tree-modes "$TREE_MODES")
fi
if [[ -n "$LIMIT" ]]; then
    cmd+=(--limit "$LIMIT")
fi
if [[ "$BUCKET_BY_PADDED_LENGTH" -eq 1 ]]; then
    cmd+=(--bucket-by-padded-length)
fi
if [[ "$OVERWRITE" -eq 1 ]]; then
    cmd+=(--overwrite)
fi
if [[ "$FAIL_FAST" -eq 1 ]]; then
    cmd+=(--fail-fast)
fi

echo "Model directory: $MODEL_DIR"
echo "Output directory: $OUTPUT_DIR"
"${cmd[@]}"
