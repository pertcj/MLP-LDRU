#!/bin/bash

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

GPU_ID=""
PYTHON_BIN="${PYTHON:-python}"
OUTPUT_DIR="$REPO_ROOT/outputs/nlp"
SEEDS=(0 1 2 3 4)
MODELS=(ldru transformer_alibi transformer_sin_cos transformer_nope)
DATASETS=(cola sst2 mrpc qqp mnli qnli ag_news dbpedia_14)
SAVE_CHECKPOINTS=1
USE_TENSORBOARD=0
EXTRA_ARGS=()

usage() {
    echo "Usage: $0 [options] [-- EXTRA_ARGS...]"
    echo
    echo "Runs the evaluated NLP appendix tasks for MLP-LDRU and Transformer variants."
    echo
    echo "Options:"
    echo "  --gpu GPU_ID              Set CUDA_VISIBLE_DEVICES."
    echo "  --python PYTHON           Python executable. Default: python, or \$PYTHON if set."
    echo "  --output-dir DIR          Output root. Default: outputs/nlp."
    echo "  --seeds \"0 1 2 3 4\"      Space- or comma-separated seeds."
    echo "  --models LIST             Space- or comma-separated models."
    echo "                            Default: ldru,transformer_alibi,transformer_sin_cos,transformer_nope."
    echo "  --datasets LIST           Space- or comma-separated datasets."
    echo "                            Default: cola,sst2,mrpc,qqp,mnli,qnli,ag_news,dbpedia_14."
    echo "  --no-save                 Skip checkpoint and metadata writing."
    echo "  --use-tensorboard         Enable TensorBoard logging."
    echo "  -h, --help                Show this help."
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
        --datasets)
            split_csv_or_space "$2"
            DATASETS=("${SPLIT_RESULT[@]}")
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

dataset_args=()
configure_dataset() {
    local dataset_id="$1"
    dataset_args=()

    case "$dataset_id" in
        cola)
            dataset_args=(--hf_dataset nyu-mll/glue --hf_subset cola --hf_max_length 64 --lr 1e-5 --batch_size 128 --steps 4000)
            ;;
        sst2)
            dataset_args=(--hf_dataset nyu-mll/glue --hf_subset sst2 --hf_max_length 64 --lr 1e-4 --batch_size 128 --steps 8000)
            ;;
        mrpc)
            dataset_args=(--hf_dataset nyu-mll/glue --hf_subset mrpc --hf_max_length 128 --lr 1e-5 --batch_size 32 --steps 4000)
            ;;
        qqp)
            dataset_args=(--hf_dataset nyu-mll/glue --hf_subset qqp --hf_max_length 256 --lr 1e-4 --batch_size 32 --steps 50000)
            ;;
        mnli)
            dataset_args=(--hf_dataset nyu-mll/glue --hf_subset mnli --hf_max_length 384 --lr 1e-4 --batch_size 32 --steps 35000)
            ;;
        qnli)
            dataset_args=(--hf_dataset nyu-mll/glue --hf_subset qnli --hf_max_length 384 --lr 1e-4 --batch_size 32 --steps 20000)
            ;;
        ag_news)
            dataset_args=(--hf_dataset ag_news --hf_max_length 512 --lr 1e-4 --batch_size 32 --steps 20000)
            ;;
        dbpedia_14)
            dataset_args=(--hf_dataset dbpedia_14 --hf_max_length 256 --lr 1e-4 --batch_size 32 --steps 30000)
            ;;
        *)
            echo "Unknown NLP dataset: $dataset_id" >&2
            return 1
            ;;
    esac
}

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
                --dropout_prob 0.01
                --operator MLP
                --assoc_loss_weight 0.1
                --weight_decay 1e-5
                --positional_encodings none
            )
            ;;
        transformer_alibi)
            model_args=(
                --architecture transformer_encoder
                --embedding_dim 128
                --num_layers 5
                --num_heads 8
                --dropout_prob 0.1
                --weight_decay 1e-5
                --positional_encodings ALIBI
            )
            ;;
        transformer_sin_cos)
            model_args=(
                --architecture transformer_encoder
                --embedding_dim 128
                --num_layers 5
                --num_heads 8
                --dropout_prob 0.1
                --weight_decay 1e-5
                --positional_encodings SIN_COS
            )
            ;;
        transformer_nope)
            model_args=(
                --architecture transformer_encoder
                --embedding_dim 128
                --num_layers 5
                --num_heads 8
                --dropout_prob 0.1
                --weight_decay 1e-5
                --positional_encodings none
            )
            ;;
        *)
            echo "Unknown NLP model: $model_id" >&2
            return 1
            ;;
    esac
}

{
    echo "NLP appendix experiment runner"
    echo "Output dir: $OUTPUT_DIR"
    echo "Models: ${MODELS[*]}"
    echo "Datasets: ${DATASETS[*]}"
    echo "Seeds: ${SEEDS[*]}"
    if [[ -n "$GPU_ID" ]]; then
        echo "GPU: $GPU_ID"
    fi
    echo
} | tee "$SUMMARY_FILE"

completed=0
failed=0
total=$((${#MODELS[@]} * ${#DATASETS[@]} * ${#SEEDS[@]}))
current=0

for dataset_id in "${DATASETS[@]}"; do
    if ! configure_dataset "$dataset_id"; then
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
            run_id="${dataset_id}_${model_id}_seed${seed}"
            checkpoint_dir="$OUTPUT_DIR/checkpoints/$run_id"
            stdout_file="$OUTPUT_DIR/logs/$run_id.out"
            stderr_file="$OUTPUT_DIR/logs/$run_id.err"

            echo "[$current/$total] Running NLP: dataset=$dataset_id model=$model_id seed=$seed" | tee -a "$SUMMARY_FILE"

            cmd=(
                "$PYTHON_BIN" "$SCRIPT_DIR/train_nlp.py"
                --seed "$seed"
                --optimizer adam
                --warmup_frac 0.2
                --l2_lambda 0.0
                --hf_tokenizer_name bert-base-uncased
                --checkpoint_dir "$checkpoint_dir"
                --tensorboard_dir "$OUTPUT_DIR/tensorboard"
                "${dataset_args[@]}"
                "${model_args[@]}"
                "${EXTRA_ARGS[@]}"
            )

            if [[ "$SAVE_CHECKPOINTS" -eq 0 ]]; then
                cmd+=(--no_save)
            fi
            if [[ "$USE_TENSORBOARD" -eq 1 ]]; then
                cmd+=(--use_tensorboard)
            fi

            "${cmd[@]}" > "$stdout_file" 2> "$stderr_file"
            exit_code=$?

            if [[ "$exit_code" -eq 0 ]]; then
                completed=$((completed + 1))
                val_line=$(grep "Validation:" "$stdout_file" "$stderr_file" 2>/dev/null | tail -1)
                test_line=$(grep "Test:" "$stdout_file" "$stderr_file" 2>/dev/null | tail -1)
                echo "  completed: $val_line" | tee -a "$SUMMARY_FILE"
                echo "  completed: $test_line" | tee -a "$SUMMARY_FILE"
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
