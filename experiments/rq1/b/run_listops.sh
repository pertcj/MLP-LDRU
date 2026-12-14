#!/bin/bash

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

GPU_ID=""
PYTHON_BIN="${PYTHON:-python}"
DATA_DIR="$SCRIPT_DIR/listops_data"
OUTPUT_DIR="$REPO_ROOT/outputs/listops"
SEEDS=(0 1 2)
MODELS=(ldru lstm transformer_alibi transformer_sin_cos transformer_nope)
TRAIN_FILES=("100k-3-9-5-40" "500k-3-9-5-40" "1M-3-9-5-40")
TEST_CONFIGS=(
    "3,9,5-20"
    "3,9,21-40"
    "3,9,41-60"
    "3,9,61-80"
    "3,14,5-20"
    "3,14,21-40"
    "3,14,41-60"
    "3,14,61-80"
    "3,14,81-100"
    "3,14,101-200"
    "5,9,5-20"
    "5,9,21-40"
    "5,9,41-60"
    "5,9,61-80"
    "5,9,81-100"
    "5,9,101-200"
    "5,14,5-20"
    "5,14,21-40"
    "5,14,41-60"
    "5,14,61-80"
    "5,14,81-100"
    "5,14,101-200"
)
TEST_PATTERN="10k-{depth}-{max_args}-{length}_test.tsv"
SAVE_CHECKPOINTS=1
USE_TENSORBOARD=0
EXTRA_ARGS=()

usage() {
    echo "Usage: $0 [options] [-- EXTRA_ARGS...]"
    echo
    echo "Runs the ListOps appendix experiments for MLP-LDRU, LSTM, and Transformer variants."
    echo
    echo "Options:"
    echo "  --gpu GPU_ID                 Set CUDA_VISIBLE_DEVICES."
    echo "  --python PYTHON              Python executable. Default: python, or \$PYTHON if set."
    echo "  --data-dir DIR               ListOps dataset root. Default: experiments/rq1/b/listops_data."
    echo "  --output-dir DIR             Output root. Default: outputs/listops."
    echo "  --seeds \"0 1 2 3 4\"             Space-separated seeds. Default: 0 1 2 3 4."
    echo "  --models LIST                Space- or comma-separated models."
    echo "                               Default: ldru,lstm,transformer_alibi,transformer_sin_cos,transformer_nope."
    echo "  --train-files LIST           Space- or comma-separated training basenames."
    echo "                               Default: 100k-3-9-5-40,500k-3-9-5-40,1M-3-9-5-40."
    echo "  --test-configs LIST          Space-separated configs, each depth,max_args,length."
    echo "  --test-pattern PATTERN       Test filename pattern. Default: 10k-{depth}-{max_args}-{length}_test.tsv."
    echo "  --no-save                    Skip checkpoint and metadata writing."
    echo "  --use-tensorboard            Enable TensorBoard logging."
    echo "  -h, --help                   Show this help."
}

split_csv_or_space() {
    local raw="$1"
    raw="${raw//,/ }"
    read -r -a SPLIT_RESULT <<< "$raw"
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
        --data-dir)
            DATA_DIR="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --seeds)
            split_csv_or_space "$2"
            SEEDS=("${SPLIT_RESULT[@]}")
            shift 2
            ;;
        --models)
            split_csv_or_space "$2"
            MODELS=("${SPLIT_RESULT[@]}")
            shift 2
            ;;
        --train-files)
            split_csv_or_space "$2"
            TRAIN_FILES=("${SPLIT_RESULT[@]}")
            shift 2
            ;;
        --test-configs)
            read -r -a TEST_CONFIGS <<< "$2"
            shift 2
            ;;
        --test-pattern)
            TEST_PATTERN="$2"
            shift 2
            ;;
        --no-save)
            SAVE_CHECKPOINTS=0
            shift
            ;;
        --use-tensorboard)
            USE_TENSORBOARD=1
            shift
            ;;
        --)
            shift
            EXTRA_ARGS=("$@")
            break
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            echo >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ -n "$GPU_ID" ]]; then
    export CUDA_VISIBLE_DEVICES="$GPU_ID"
fi

mkdir -p "$OUTPUT_DIR/logs" "$OUTPUT_DIR/checkpoints" "$OUTPUT_DIR/tensorboard"
SUMMARY_FILE="$OUTPUT_DIR/summary_$(date +"%Y%m%d_%H%M%S").txt"

model_args=()
configure_model() {
    local model_id="$1"
    model_args=()

    case "$model_id" in
        ldru)
            model_args=(
                --architecture ldru
                --embedding_dim 256
                --num_layers 1
                --dropout_prob 0.05
                --lr 2.5e-4
                --optimizer adam
                --operator MLP
                --activation silu
                --assoc_loss_weight 1.0
                --l2_lambda 0.0
            )
            ;;
        lstm)
            model_args=(
                --architecture lstm
                --embedding_dim 1024
                --num_layers 1
                --dropout_prob 0.0
                --lr 1e-4
                --optimizer adam
                --l2_lambda 0.0
            )
            ;;
        transformer_alibi)
            model_args=(
                --architecture transformer_encoder
                --embedding_dim 128
                --num_layers 5
                --num_heads 8
                --dropout_prob 0.0
                --lr 5e-5
                --optimizer adam
                --positional_encodings ALIBI
                --l2_lambda 0.0
            )
            ;;
        transformer_sin_cos)
            model_args=(
                --architecture transformer_encoder
                --embedding_dim 128
                --num_layers 5
                --num_heads 8
                --dropout_prob 0.0
                --lr 5e-5
                --optimizer adam
                --positional_encodings SIN_COS
                --l2_lambda 0.0
            )
            ;;
        transformer_nope)
            model_args=(
                --architecture transformer_encoder
                --embedding_dim 128
                --num_layers 5
                --num_heads 8
                --dropout_prob 0.0
                --lr 5e-5
                --optimizer adam
                --positional_encodings none
                --l2_lambda 0.0
            )
            ;;
        *)
            echo "Unknown ListOps model: $model_id" >&2
            return 1
            ;;
    esac
}

require_listops_data() {
    local train_file="$1"
    local training_dir="$DATA_DIR/training"
    local test_dir="$DATA_DIR/test"
    local missing=0

    if [[ ! -f "$training_dir/${train_file}_train.tsv" ]]; then
        echo "Missing training file: $training_dir/${train_file}_train.tsv" >&2
        missing=1
    fi
    if [[ ! -f "$training_dir/${train_file}_val.tsv" ]]; then
        echo "Missing validation file: $training_dir/${train_file}_val.tsv" >&2
        missing=1
    fi

    for config in "${TEST_CONFIGS[@]}"; do
        IFS=',' read -r depth max_args length <<< "$config"
        local test_file="${TEST_PATTERN/\{depth\}/$depth}"
        test_file="${test_file/\{max_args\}/$max_args}"
        test_file="${test_file/\{length\}/$length}"
        if [[ ! -f "$test_dir/$test_file" ]]; then
            echo "Missing test file: $test_dir/$test_file" >&2
            missing=1
        fi
    done

    return "$missing"
}

{
    echo "ListOps appendix experiment runner"
    echo "Data dir: $DATA_DIR"
    echo "Output dir: $OUTPUT_DIR"
    echo "Models: ${MODELS[*]}"
    echo "Train files: ${TRAIN_FILES[*]}"
    echo "Test configs: ${TEST_CONFIGS[*]}"
    echo "Seeds: ${SEEDS[*]}"
    if [[ -n "$GPU_ID" ]]; then
        echo "GPU: $GPU_ID"
    fi
    echo
} | tee "$SUMMARY_FILE"

completed=0
failed=0
total=$((${#MODELS[@]} * ${#TRAIN_FILES[@]} * ${#SEEDS[@]}))
current=0

for train_file in "${TRAIN_FILES[@]}"; do
    if ! require_listops_data "$train_file"; then
        echo "Required ListOps data is missing for train file $train_file." | tee -a "$SUMMARY_FILE"
        failed=$((failed + (${#MODELS[@]} * ${#SEEDS[@]})))
        continue
    fi

    for model_id in "${MODELS[@]}"; do
        if ! configure_model "$model_id"; then
            failed=$((failed + ${#SEEDS[@]}))
            continue
        fi

        for seed in "${SEEDS[@]}"; do
            current=$((current + 1))
            run_id="${train_file}_${model_id}_seed${seed}"
            checkpoint_dir="$OUTPUT_DIR/checkpoints/$run_id"
            stdout_file="$OUTPUT_DIR/logs/$run_id.out"
            stderr_file="$OUTPUT_DIR/logs/$run_id.err"

            echo "[$current/$total] Running ListOps: train_file=$train_file model=$model_id seed=$seed" | tee -a "$SUMMARY_FILE"

            cmd=(
                "$PYTHON_BIN" "$SCRIPT_DIR/train.py"
                --data_dir "$DATA_DIR"
                --train_file "$train_file"
                --test_pattern "$TEST_PATTERN"
                --test_configs "${TEST_CONFIGS[@]}"
                --seed "$seed"
                --batch_size 128
                --steps 200000
                --warmup_frac 0.2
                --checkpoint_dir "$checkpoint_dir"
                --tensorboard_dir "$OUTPUT_DIR/tensorboard"
                "${model_args[@]}"
                "${EXTRA_ARGS[@]}"
            )

            if [[ "$SAVE_CHECKPOINTS" -eq 0 ]]; then
                cmd+=(--no_save)
            fi
            if [[ "$USE_TENSORBOARD" -eq 0 ]]; then
                cmd+=(--no_tensorboard)
            fi

            "${cmd[@]}" > "$stdout_file" 2> "$stderr_file"
            exit_code=$?

            if [[ "$exit_code" -eq 0 ]]; then
                completed=$((completed + 1))
                val_acc=$(grep "Final Validation" "$stdout_file" "$stderr_file" 2>/dev/null | tail -1 | awk -F'Accuracy=' '{print $2}')
                echo "  completed: validation_accuracy=$val_acc" | tee -a "$SUMMARY_FILE"
            else
                failed=$((failed + 1))
                echo "  failed: exit_code=$exit_code stdout=$stdout_file stderr=$stderr_file" | tee -a "$SUMMARY_FILE"
            fi
            echo | tee -a "$SUMMARY_FILE"
        done
    done
done

{
    echo "Summary"
    echo "Completed: $completed"
    echo "Failed: $failed"
    echo "Total scheduled: $total"
} | tee -a "$SUMMARY_FILE"

if [[ "$failed" -gt 0 ]] || [[ "$completed" -eq 0 ]]; then
    exit 1
fi
