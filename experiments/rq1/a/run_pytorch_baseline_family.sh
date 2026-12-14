#!/bin/bash

set -u

if [ -z "${BASELINE_NAME:-}" ] || [ -z "${TRAIN_SCRIPT:-}" ] || [ -z "${TASK_FAMILY:-}" ] || [ -z "${DEFAULT_LR:-}" ]; then
    echo "BASELINE_NAME, TRAIN_SCRIPT, TASK_FAMILY, and DEFAULT_LR must be set by the wrapper script." >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

GPU_ID=""
PYTHON_BIN="${PYTHON:-python}"
TRAIN_ROOT="$REPO_ROOT/train_data"
EVAL_ROOT="$REPO_ROOT/eval_data"
TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
RESULTS_ROOT="$REPO_ROOT/outputs/rq1/a/pytorch_baselines/${BASELINE_NAME}/${TASK_FAMILY}_${TIMESTAMP}"
SEEDS=(0 1 2)
EXTRA_ARGS=()
COMMAND_NAME="${WRAPPER_NAME:-$0}"

usage() {
    echo "Usage: $COMMAND_NAME [--gpu GPU_ID] [--python PYTHON] [--train-root DIR] [--eval-root DIR] [--results-dir DIR] [--seeds \"0 1 2\"] [-- EXTRA_ARGS...]"
    echo "  --gpu GPU_ID         Set CUDA_VISIBLE_DEVICES to GPU_ID."
    echo "  --python PYTHON      Python executable. Default: python, or \$PYTHON if set."
    echo "  --train-root DIR     Training shard root. Default: $TRAIN_ROOT."
    echo "  --eval-root DIR      Evaluation shard root. Default: $EVAL_ROOT."
    echo "  --results-dir DIR    Output root for JSON, stdout, stderr, and summary files."
    echo "  --seeds \"0 1 2\"     Space-separated seeds. Default: 0 1 2."
    echo "  -- EXTRA_ARGS...     Extra arguments passed to the Python trainer."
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
        --train-root)
            TRAIN_ROOT="$2"
            shift 2
            ;;
        --eval-root)
            EVAL_ROOT="$2"
            shift 2
            ;;
        --results-dir)
            RESULTS_ROOT="$2"
            shift 2
            ;;
        --seeds)
            read -r -a SEEDS <<< "$2"
            shift 2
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
            usage >&2
            exit 1
            ;;
    esac
done

if [ -n "$GPU_ID" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU_ID"
fi

case "$TASK_FAMILY" in
    deletang)
        TASKS=("even_pairs" "modular_arithmetic" "parity_check" "cycle_navigation")
        ;;
    bhattamishra)
        TASKS=("abab_star" "aa_bb_cc_dd_ee" "ab_star_d_bc_star" "abc_star_a_c_star")
        ;;
    d_n)
        TASKS=("d_2" "d_3" "d_4" "d_6" "d_8" "d_12")
        ;;
    prefix)
        TASKS=("p1_s2" "p2_s2" "p4_s2" "p1_s4" "p2_s4" "p4_s4")
        ;;
    tomita)
        TASKS=("tomita_3" "tomita_4" "tomita_5" "tomita_6" "tomita_7")
        ;;
    *)
        echo "Unknown TASK_FAMILY: $TASK_FAMILY" >&2
        exit 1
        ;;
esac

mkdir -p "$RESULTS_ROOT/logs"
SUMMARY_FILE="$RESULTS_ROOT/summary.txt"

{
    echo "PyTorch baseline experiment"
    echo "Baseline: $BASELINE_NAME"
    echo "Task family: $TASK_FAMILY"
    echo "Train script: $TRAIN_SCRIPT"
    echo "Train root: $TRAIN_ROOT"
    echo "Eval root: $EVAL_ROOT"
    echo "Results root: $RESULTS_ROOT"
    echo "Seeds: ${SEEDS[*]}"
    echo "Learning rate: $DEFAULT_LR"
    if [ -n "$GPU_ID" ]; then
        echo "GPU: $GPU_ID"
    fi
    if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
        echo "Extra trainer args: ${EXTRA_ARGS[*]}"
    fi
    echo
} | tee "$SUMMARY_FILE"

total_experiments=$((${#TASKS[@]} * ${#SEEDS[@]}))
current_experiment=0
completed=0
failed=0
skipped=0

for task in "${TASKS[@]}"; do
    train_task_dir="$TRAIN_ROOT/$task"
    eval_task_dir="$EVAL_ROOT/$task"

    if [ ! -d "$train_task_dir" ]; then
        echo "Skipping $task: missing training directory $train_task_dir" | tee -a "$SUMMARY_FILE"
        skipped=$((skipped + ${#SEEDS[@]}))
        continue
    fi

    if [ ! -d "$eval_task_dir" ]; then
        echo "Skipping $task: missing evaluation directory $eval_task_dir" | tee -a "$SUMMARY_FILE"
        skipped=$((skipped + ${#SEEDS[@]}))
        continue
    fi

    for seed in "${SEEDS[@]}"; do
        current_experiment=$((current_experiment + 1))
        output_file="$RESULTS_ROOT/logs/${task}_seed${seed}_${BASELINE_NAME}.out"
        error_file="$RESULTS_ROOT/logs/${task}_seed${seed}_${BASELINE_NAME}.err"

        echo "[$current_experiment/$total_experiments] Running $BASELINE_NAME: task=$task seed=$seed lr=$DEFAULT_LR" | tee -a "$SUMMARY_FILE"

        "$PYTHON_BIN" "$TRAIN_SCRIPT" \
            --task "$task" \
            --train-root "$TRAIN_ROOT" \
            --eval-root "$EVAL_ROOT" \
            --lr "$DEFAULT_LR" \
            --seed "$seed" \
            --results-dir "$RESULTS_ROOT" \
            "${EXTRA_ARGS[@]}" \
            > "$output_file" 2> "$error_file"

        exit_code=$?
        if [ "$exit_code" -eq 0 ]; then
            completed=$((completed + 1))
            id_acc=$(grep "ID accuracy" "$error_file" "$output_file" 2>/dev/null | tail -1 | awk '{print $NF}')
            ood_acc=$(grep "OOD accuracy" "$error_file" "$output_file" 2>/dev/null | tail -1 | awk '{print $NF}')
            echo "  completed: ID=$id_acc OOD=$ood_acc" | tee -a "$SUMMARY_FILE"
        else
            failed=$((failed + 1))
            echo "  failed: exit_code=$exit_code stderr=$error_file stdout=$output_file" | tee -a "$SUMMARY_FILE"
        fi
        echo | tee -a "$SUMMARY_FILE"
    done
done

{
    echo "Summary"
    echo "Completed: $completed"
    echo "Failed: $failed"
    echo "Skipped: $skipped"
    echo "Total scheduled: $total_experiments"
} | tee -a "$SUMMARY_FILE"

if [ "$failed" -gt 0 ] || [ "$completed" -eq 0 ]; then
    exit 1
fi
