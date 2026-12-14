#!/usr/bin/env bash
# Bash 4+; run from an environment where mlp_ldru is importable.
set -uo pipefail

GPU_LIST="${CUDA_VISIBLE_DEVICES:-0}"
JOBS_PER_GPU=3
PYTHON_BIN="${PYTHON:-python}"
RESULTS_ROOT="outputs/rq4/ldru_operators"
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: bash run_operator_ablation.sh [options]
  --gpus 0,1,2         Comma-separated GPU IDs (default: CUDA_VISIBLE_DEVICES or 0)
  --gpu GPU_ID         Alias for --gpus
  --jobs-per-gpu N    Maximum concurrent experiments per GPU (default: 3)
  --python PYTHON     Python executable (default: $PYTHON or python)
  --results-dir DIR   Reusable results directory (default: outputs/rq4/ldru_operators)
  --dry-run          Print all commands without launching experiments or writing results
  -h, --help         Show this help

All runs for one seed finish before the next seed starts.
Runs containing a .pkl model file anywhere inside their experiment folder are skipped.
Summary and exit-status files are not used to decide whether to skip a run.
To resume an older timestamped run, pass that timestamped directory itself.
EOF
}

die() { printf 'Error: %s\n' "$*" >&2; exit 1; }

while (( $# )); do
    case "$1" in
        --gpus|--gpu|--jobs-per-gpu|--python|--results-dir)
            (( $# >= 2 )) && [[ -n "$2" && "$2" != --* ]] || die "Missing value for $1"
            case "$1" in
                --gpus|--gpu) GPU_LIST="$2" ;;
                --jobs-per-gpu) JOBS_PER_GPU="$2" ;;
                --python) PYTHON_BIN="$2" ;;
                --results-dir) RESULTS_ROOT="$2" ;;
            esac
            shift 2
            ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown option: $1" ;;
    esac
done

[[ "$JOBS_PER_GPU" =~ ^[1-9][0-9]*$ ]] || die "--jobs-per-gpu must be a positive integer"
[[ -n "$GPU_LIST" && "$GPU_LIST" != ,* && "$GPU_LIST" != *, && "$GPU_LIST" != *,,* ]] || die "Invalid GPU list"
IFS=',' read -r -a GPUS <<< "$GPU_LIST"
declare -A SEEN_GPUS=()
for gpu in "${GPUS[@]}"; do
    [[ "$gpu" =~ ^[[:alnum:]_./-]+$ ]] || die "Invalid GPU ID: $gpu"
    [[ -z "${SEEN_GPUS[$gpu]:-}" ]] || die "Duplicate GPU ID: $gpu"
    SEEN_GPUS["$gpu"]=1
done
command -v "$PYTHON_BIN" >/dev/null 2>&1 || die "Python executable not found: $PYTHON_BIN"

# Each entry is: task [n [num_symbols]]. These are all 25 configurations.
CONFIGS=(
    "even_pairs"
    "parity_check"
    "cycle_navigation"
    "modular_arithmetic"
    "abab_star"
    "aa_bb_cc_dd_ee"
    "ab_star_d_bc_star"
    "abc_star_a_c_star"
    "tomita_3"
    "tomita_4"
    "tomita_5"
    "tomita_6"
    "tomita_7"
    "d_n 2"
    "d_n 3"
    "d_n 4"
    "d_n 6"
    "d_n 8"
    "d_n 12"
    "n_prefix_symbols 1 2"
    "n_prefix_symbols 1 4"
    "n_prefix_symbols 2 2"
    "n_prefix_symbols 2 4"
    "n_prefix_symbols 4 2"
    "n_prefix_symbols 4 4"
)
SEEDS=(0 1 2)
OPERATORS=(elementwise_sum gated_sum linear GRC)

DEFAULT_LR=1e-3
DEFAULT_STEPS=100000
DEFAULT_DROPOUT=0.25

# Overrides can use a task name or a full configuration name, e.g. d_n_2.
declare -A LEARNING_RATES=( [d_n]=1e-4 )
declare -A TRAINING_STEPS=(
    [modular_arithmetic]=1000000
    [d_n]=1000000
    [d_n_2]=100000
    [d_n_3]=100000
)
declare -A DROPOUT_PROBS=(
    [even_pairs]=0.1
    [parity_check]=0.1
    [cycle_navigation]=0.1
    [modular_arithmetic]=0.1
)

ARCHITECTURE=ldru
BATCH_SIZE=256
SEQUENCE_LENGTH=40
EMBEDDING_DIM=64
NUM_LAYERS=1
OPTIMIZER=amsgrad
MAX_RANGE_TEST_LENGTH=500

configure_task() {
    read -r task n num_symbols <<< "$1"
    config_name="$task"
    extra_args=()
    case "$task" in
        d_n)
            config_name="${task}_${n}"
            extra_args=(--n "$n")
            ;;
        n_prefix_symbols)
            config_name="${task}_${n}_${num_symbols}"
            extra_args=(--n "$n" --num_symbols "$num_symbols")
            ;;
        # Add task-specific arguments here, using extra_args=(--flag value ...).
    esac
    lr=${LEARNING_RATES[$config_name]:-${LEARNING_RATES[$task]:-$DEFAULT_LR}}
    steps=${TRAINING_STEPS[$config_name]:-${TRAINING_STEPS[$task]:-$DEFAULT_STEPS}}
    dropout=${DROPOUT_PROBS[$config_name]:-${DROPOUT_PROBS[$task]:-$DEFAULT_DROPOUT}}
}

RESULTS_DIR="$RESULTS_ROOT"
TOTAL=$((${#CONFIGS[@]} * ${#OPERATORS[@]} * ${#SEEDS[@]}))
SLOT_COUNT=$((${#GPUS[@]} * JOBS_PER_GPU))
LOG_FILE="$RESULTS_DIR/experiment_log.txt"
SUMMARY_FILE="$RESULTS_DIR/summary.tsv"

if (( ! DRY_RUN )); then
    mkdir -p "$RESULTS_DIR" || die "Cannot create $RESULTS_DIR"
    if [[ ! -s "$SUMMARY_FILE" ]]; then
        printf 'configuration\tseed\toperator\tgpu\tlr\tsteps\tdropout\texit_code\tood_accuracy\trun_dir\n' > "$SUMMARY_FILE" || exit 1
    fi
fi

is_complete() {
    [[ -d "$run_dir" ]] || return 1
    [[ -n "$(find "$run_dir" -type f -name '*.pkl' -print -quit)" ]]
}

log() {
    if (( DRY_RUN )); then
        printf '%s\n' "$*"
    else
        printf '%s\n' "$*" | tee -a "$LOG_FILE"
    fi
}

declare -a SLOT_PIDS=() SLOT_DIRS=() SLOT_DETAILS=()
FAILURES=0
COMPLETED=0
SKIPPED=0

# Python processes are launched directly so these are the actual training PIDs.
cleanup() {
    local pid
    for pid in "${SLOT_PIDS[@]}"; do
        if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || :; fi
    done
    for pid in "${SLOT_PIDS[@]}"; do
        if [[ -n "$pid" ]]; then wait "$pid" 2>/dev/null || :; fi
    done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

finish_slot() {
    local slot=$1 exit_code=0 score run_dir
    run_dir=${SLOT_DIRS[$slot]}
    wait "${SLOT_PIDS[$slot]}" || exit_code=$?
    printf '%s\n' "$exit_code" > "$run_dir/exit_code.txt" || die "Cannot record exit status in $run_dir"
    score=$(awk 'tolower($0) ~ /ood accuracy:/ {score=$3} END {print score}' "$run_dir/stdout.txt")
    [[ -n "$score" ]] || score=NA
    printf '%s\t%s\t%s\t%s\n' "${SLOT_DETAILS[$slot]}" "$exit_code" "$score" "$run_dir" >> "$SUMMARY_FILE"
    COMPLETED=$((COMPLETED + 1))
    if (( exit_code != 0 )); then
        FAILURES=$((FAILURES + 1))
        log "[$COMPLETED/$TOTAL completed] FAILED (exit $exit_code): $run_dir; see stderr.txt"
    else
        log "[$COMPLETED/$TOTAL completed] OOD accuracy=$score: $run_dir"
    fi
    SLOT_PIDS[$slot]=""
}

acquire_slot() {
    local candidate pid
    while :; do
        for ((candidate=0; candidate<SLOT_COUNT; candidate++)); do
            pid=${SLOT_PIDS[$candidate]:-}
            if [[ -n "$pid" ]] && ! kill -0 "$pid" 2>/dev/null; then
                finish_slot "$candidate"
                pid=""
            fi
            if [[ -z "$pid" ]]; then
                available_slot=$candidate
                return
            fi
        done
        sleep 0.2
    done
}

log "Configurations=${#CONFIGS[@]}, operators=${#OPERATORS[@]}, seeds=${SEEDS[*]}, total=$TOTAL"
log "GPUs=$GPU_LIST; jobs per GPU=$JOBS_PER_GPU; maximum concurrent experiments=$SLOT_COUNT"
log "Results: $RESULTS_DIR"

current_experiment=0
for seed in "${SEEDS[@]}"; do
    log "Starting seed $seed"
    for config in "${CONFIGS[@]}"; do
        configure_task "$config"
        for operator in "${OPERATORS[@]}"; do
            current_experiment=$((current_experiment + 1))
            run_dir="$RESULTS_DIR/$config_name/$operator/seed$seed"
            if is_complete; then
                SKIPPED=$((SKIPPED + 1))
                log "[$current_experiment/$TOTAL checked] SKIPPED (.pkl model exists): $run_dir"
                continue
            fi
            cmd=(
                "$PYTHON_BIN" -m mlp_ldru.training.example
                --task "$task" "${extra_args[@]}"
                --operator "$operator" --seed "$seed"
                --lr "$lr" --steps "$steps"
                --architecture "$ARCHITECTURE"
                --batch_size "$BATCH_SIZE" --sequence_length "$SEQUENCE_LENGTH"
                --embedding_dim "$EMBEDDING_DIM" --num_layers "$NUM_LAYERS"
                --dropout_prob "$dropout" --optimizer "$OPTIMIZER"
                --max_range_test_length "$MAX_RANGE_TEST_LENGTH"
                --save --save-path "$run_dir"
            )
            if (( DRY_RUN )); then
                # Assignment is illustrative; live runs use whichever GPU slot is free.
                gpu=${GPUS[$(((current_experiment - 1) % SLOT_COUNT / JOBS_PER_GPU))]}
                printf 'CUDA_VISIBLE_DEVICES=%q ' "$gpu"
                printf '%q ' "${cmd[@]}"
                printf '\n'
                continue
            fi
            acquire_slot
            slot=$available_slot
            gpu=${GPUS[$((slot / JOBS_PER_GPU))]}
            mkdir -p "$run_dir" || die "Cannot create $run_dir"
            # Record process status for reporting; model presence controls skipping.
            printf 'RUNNING\n' > "$run_dir/exit_code.txt" || die "Cannot record running status in $run_dir"
            log "[$current_experiment/$TOTAL launched] $config_name; operator=$operator; seed=$seed; GPU=$gpu; lr=$lr; steps=$steps; dropout=$dropout"
            CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" > "$run_dir/stdout.txt" 2> "$run_dir/stderr.txt" &
            SLOT_PIDS[$slot]=$!
            SLOT_DIRS[$slot]=$run_dir
            printf -v 'SLOT_DETAILS[slot]' '%s\t%s\t%s\t%s\t%s\t%s\t%s' \
                "$config_name" "$seed" "$operator" "$gpu" "$lr" "$steps" "$dropout"
        done
    done
    # Seed barrier: wait for every active experiment before advancing.
    for ((slot=0; slot<SLOT_COUNT; slot++)); do
        if [[ -n "${SLOT_PIDS[$slot]:-}" ]]; then finish_slot "$slot"; fi
    done
    log "Finished seed $seed"
done

if (( DRY_RUN )); then
    log "Dry run: $((TOTAL - SKIPPED)) commands; skipped=$SKIPPED; no experiments launched."
else
    log "Completed $COMPLETED experiments this invocation; skipped=$SKIPPED; failures=$FAILURES"
    log "Summary: $SUMMARY_FILE"
fi
(( FAILURES == 0 ))
