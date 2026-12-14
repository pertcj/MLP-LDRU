#!/bin/bash

# Train RT-MLP-LDRU checkpoints for the selected tasks that did not generalize
# well enough under random-tree evaluation.
# RT-MLP-LDRU denotes MLP-LDRU trained with a mixed balanced/random tree distribution.

GPU_ID=""
PYTHON_BIN="${PYTHON_BIN:-python}"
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
        -h|--help)
            echo "Usage: $0 [--gpu GPU_ID] [--python PYTHON]"
            echo "  --gpu GPU_ID    Set CUDA_VISIBLE_DEVICES to GPU_ID"
            echo "  --python PYTHON  Python executable to use. Default: python"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

if [ -n "$GPU_ID" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU_ID"
    echo "Using GPU: $GPU_ID"
else
    echo "No GPU specified, using default GPU configuration"
fi

SEEDS=(0 1 2)
DELETANG_TASKS=(
    "modular_arithmetic"
)
BHATTAMISHRA_TASKS=("abab_star" "aa_bb_cc_dd_ee")
D_N_VALUES=(2 3 4 6 8 12)
PREFIX_N_VALUES=(2 4)
PREFIX_NUM_SYMBOLS_VALUES=(2 4)
TOMITA_TASKS=(
    "tomita_3"
    "tomita_4"
    "tomita_5"
    "tomita_7"
)

ARCHITECTURE="rt_ldru"
OPERATOR="MLP"
BATCH_SIZE=256
SEQUENCE_LENGTH=40
EMBEDDING_DIM=64
NUM_LAYERS=1
OPTIMIZER="amsgrad"
MAX_RANGE_TEST_LENGTH=500
RT_TREE_MODE="mixed"
RT_RANDOM_TREE_PROB=0.5
RT_EVAL_TREE_MODE="balanced"
SAVE_PATH="$REPO_ROOT/models/rt-mlp-ldru"
RESULTS_DIR="$REPO_ROOT/outputs/rq2/${ARCHITECTURE}_models"
LOG_FILE="$RESULTS_DIR/experiment.log"
SUMMARY_FILE="$RESULTS_DIR/summary.log"

mkdir -p "$RESULTS_DIR" "$SAVE_PATH"

echo "Starting RT-MLP-LDRU model training at $(date)" | tee "$LOG_FILE"
echo "Results will be saved in: $RESULTS_DIR" | tee -a "$LOG_FILE"
echo "Checkpoints will be saved in: $SAVE_PATH" | tee -a "$LOG_FILE"
echo "Architecture: $ARCHITECTURE" | tee -a "$LOG_FILE"
echo "Operator: $OPERATOR" | tee -a "$LOG_FILE"
echo "RT tree mode: $RT_TREE_MODE" | tee -a "$LOG_FILE"
echo "RT random tree probability: $RT_RANDOM_TREE_PROB" | tee -a "$LOG_FILE"
echo "RT eval tree mode: $RT_EVAL_TREE_MODE" | tee -a "$LOG_FILE"
echo "Seeds: ${SEEDS[*]}" | tee -a "$LOG_FILE"
if [ -n "$GPU_ID" ]; then
    echo "GPU: $GPU_ID" | tee -a "$LOG_FILE"
fi
echo "----------------------------------------" | tee -a "$LOG_FILE"

total_tasks=$((${#DELETANG_TASKS[@]} + ${#BHATTAMISHRA_TASKS[@]} + ${#D_N_VALUES[@]} +
    ${#PREFIX_N_VALUES[@]} * ${#PREFIX_NUM_SYMBOLS_VALUES[@]} + ${#TOMITA_TASKS[@]}))
total_experiments=$((total_tasks * ${#SEEDS[@]}))
current_experiment=0

echo "Total experiments: $total_experiments" | tee -a "$LOG_FILE"
echo "RT-MLP-LDRU Training Summary" > "$SUMMARY_FILE"
echo "======================================" >> "$SUMMARY_FILE"
echo "Timestamp: $(date)" >> "$SUMMARY_FILE"
echo "Architecture: $ARCHITECTURE" >> "$SUMMARY_FILE"
echo "Operator: $OPERATOR" >> "$SUMMARY_FILE"
echo "Checkpoint directory: $SAVE_PATH" >> "$SUMMARY_FILE"
echo "" >> "$SUMMARY_FILE"

run_experiment() {
    local label="$1"
    local task="$2"
    local seed="$3"
    local lr="$4"
    local steps="$5"
    local dropout_prob="$6"
    shift 6
    local extra_args=("$@")

    current_experiment=$((current_experiment + 1))
    local output_file="$RESULTS_DIR/${label}_seed${seed}_${ARCHITECTURE}.out"
    local error_file="$RESULTS_DIR/${label}_seed${seed}_${ARCHITECTURE}.err"

    echo "[$current_experiment/$total_experiments] Running: $label, Seed=$seed, LR=$lr, Steps=$steps" | tee -a "$LOG_FILE"

    "$PYTHON_BIN" -m mlp_ldru.training.example \
        --task "$task" \
        --seed "$seed" \
        --lr "$lr" \
        --steps "$steps" \
        --architecture "$ARCHITECTURE" \
        --operator "$OPERATOR" \
        --rt_tree_mode "$RT_TREE_MODE" \
        --rt_random_tree_prob "$RT_RANDOM_TREE_PROB" \
        --rt_eval_tree_mode "$RT_EVAL_TREE_MODE" \
        --batch_size "$BATCH_SIZE" \
        --sequence_length "$SEQUENCE_LENGTH" \
        --embedding_dim "$EMBEDDING_DIM" \
        --num_layers "$NUM_LAYERS" \
        --dropout_prob "$dropout_prob" \
        --optimizer "$OPTIMIZER" \
        --max_range_test_length "$MAX_RANGE_TEST_LENGTH" \
        --save \
        --save-path "$SAVE_PATH" \
        "${extra_args[@]}" \
        > "$output_file" 2> "$error_file"

    local exit_code=$?
    if [ $exit_code -eq 0 ]; then
        local score
        score=$(grep "OOD Accuracy:" "$output_file" | tail -1 | awk '{print $3}')
        echo "  -> Completed successfully. OOD Accuracy: $score" | tee -a "$LOG_FILE"
        echo "$label seed=$seed status=ok ood_accuracy=$score" >> "$SUMMARY_FILE"
    else
        echo "  -> Failed with exit code $exit_code" | tee -a "$LOG_FILE"
        echo "  -> Check $error_file for error details" | tee -a "$LOG_FILE"
        echo "$label seed=$seed status=failed exit_code=$exit_code" >> "$SUMMARY_FILE"
    fi
    echo "" | tee -a "$LOG_FILE"
}

for task in "${DELETANG_TASKS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        steps=100000
        if [ "$task" = "modular_arithmetic" ]; then
            steps=1000000
        fi
        run_experiment "$task" "$task" "$seed" "1e-3" "$steps" "0.1"
    done
done

for n in "${D_N_VALUES[@]}"; do
    for seed in "${SEEDS[@]}"; do
        steps=1000000
        if [ "$n" = "2" ] || [ "$n" = "3" ]; then
            steps=100000
        fi
        run_experiment "d_n_n${n}" "d_n" "$seed" "1e-4" "$steps" "0.25" --n "$n"
    done
done

for n in "${PREFIX_N_VALUES[@]}"; do
    for num_symbols in "${PREFIX_NUM_SYMBOLS_VALUES[@]}"; do
        for seed in "${SEEDS[@]}"; do
            run_experiment "n_prefix_symbols_n${n}_symbols${num_symbols}" "n_prefix_symbols" "$seed" "1e-3" "100000" "0.25" --n "$n" --num_symbols "$num_symbols"
        done
    done
done

for task in "${BHATTAMISHRA_TASKS[@]}" "${TOMITA_TASKS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        run_experiment "$task" "$task" "$seed" "1e-3" "100000" "0.25"
    done
done

echo "Experiment completed at $(date)" | tee -a "$LOG_FILE"
echo "Summary report saved to: $SUMMARY_FILE" | tee -a "$LOG_FILE"
echo "Checkpoints saved in: $SAVE_PATH" | tee -a "$LOG_FILE"
