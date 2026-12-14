#!/usr/bin/env bash

# Run one RQ1a task using the paper's JAX training presets.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TASK=""
TASK_N=2
NUM_SYMBOLS=2
GPU_ID=""
OUTPUT_DIR=""
PYTHON_BIN="${PYTHON:-python}"
MODELS=(ldru rnn lstm transformer/nope transformer/alibi transformer/randomized_rope regulargpt s5 sdssm)
SEEDS=(0 1 2)
EXTRA_ARGS=()
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: train_task.sh --task TASK --output-dir DIR [options] [-- TRAINER_ARGS...]

Train one task across models and seeds, sequentially on the selected GPU.

  --task TASK            Task name registered in training/constants.py.
  --n N                  Dyck depth or prefix length (default: 2).
  --num-symbols N        Prefix alphabet size (default: 2).
  --gpu GPU_ID           Set CUDA_VISIBLE_DEVICES (otherwise inherit it).
  --models LIST          Models separated by commas or spaces; may be unquoted.
  --seeds LIST           Seeds separated by commas or spaces (default: 0 1 2).
  --output-dir DIR       Save checkpoints, run.out, and run.err beneath DIR.
  --python PYTHON        Python executable (default: $PYTHON or python).
  --dry-run              Print commands without training or creating outputs.
  -- TRAINER_ARGS...     Extra arguments for mlp_ldru.training.example.
  -h, --help             Show this help.

Default models:
  ldru rnn lstm transformer/nope transformer/alibi transformer/randomized_rope
  regulargpt s5 sdssm

Dyck tasks use a learning rate of 1e-4. RegularGPT and SD-SSM use it for all tasks.
Modular Arithmetic and Dyck depths of four or greater train for 1M steps. Other paper tasks use 100k.
Extra trainer arguments can override training settings (e.g. --steps).

Outputs: DIR/TASK_CONFIGURATION/MODEL/seedSEED/{*.pkl,run.out,run.err}
Commands and completion status are appended to DIR/experiment_log.txt.
Relative output paths are resolved from the caller's working directory.
Failures are logged; subsequent runs continue, with a nonzero final exit code.

Example:
  ./experiments/rq1/a/train_task.sh --task ab_star_d_bc_star --gpu 0 \
      --models "rnn lstm transformer/alibi" --seeds "0,1,2" \
      --output-dir outputs/rq1/a/new_tasks
EOF
}

die() { echo "Error: $*" >&2; exit 1; }

require_value() {
    [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || die "$1 requires a value."
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --task|--n|--num-symbols|--gpu|--output-dir|--results-dir|--python)
            require_value "$@"
            case "$1" in
                --task) TASK="$2" ;;
                --n) TASK_N="$2" ;;
                --num-symbols) NUM_SYMBOLS="$2" ;;
                --gpu) GPU_ID="$2" ;;
                --output-dir|--results-dir) OUTPUT_DIR="$2" ;;
                --python) PYTHON_BIN="$2" ;;
            esac
            shift 2
            ;;
        --models|--architectures|--seeds)
            option="$1"
            shift
            values=()
            while [[ $# -gt 0 && "$1" != -* ]]; do
                raw="${1//,/ }"
                read -r -a items <<< "$raw"
                values+=("${items[@]}")
                shift
            done
            [[ ${#values[@]} -gt 0 ]] || die "$option requires a nonempty list."
            if [[ "$option" == --seeds ]]; then
                SEEDS=("${values[@]}")
            else
                MODELS=("${values[@]}")
            fi
            ;;
        --dry-run) DRY_RUN=1; shift ;;
        --) shift; EXTRA_ARGS=("$@"); break ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown option: $1. Use --help for usage." ;;
    esac
done

[[ -n "$TASK" ]] || die "--task is required."
[[ "$TASK" =~ ^[a-zA-Z0-9_]+$ ]] || die "Invalid task name: $TASK"
[[ -n "$OUTPUT_DIR" ]] || die "--output-dir is required."
[[ "$TASK_N" =~ ^[1-9][0-9]*$ ]] || die "--n must be a positive integer."
[[ "$NUM_SYMBOLS" =~ ^[1-9][0-9]*$ ]] || die "--num-symbols must be a positive integer."
for model in "${MODELS[@]}"; do
    case "$model" in
        ldru|rt_ldru|rnn|lstm|transformer/nope|transformer/alibi|transformer/randomized_rope|regulargpt|s5|sdssm) ;;
        *) die "Unsupported model: $model. See --help for available models." ;;
    esac
done
for seed in "${SEEDS[@]}"; do
    [[ "$seed" =~ ^[0-9]+$ ]] || die "Seeds must be nonnegative integers: $seed"
done

# Resolve paths before changing directory so callers can launch from anywhere.
if [[ "$PYTHON_BIN" == */* && "$PYTHON_BIN" != /* ]]; then
    PYTHON_BIN="$PWD/$PYTHON_BIN"
fi
command -v "$PYTHON_BIN" >/dev/null || die "Python executable not found: $PYTHON_BIN"
[[ "$OUTPUT_DIR" == /* ]] || OUTPUT_DIR="$PWD/$OUTPUT_DIR"
[[ -z "$GPU_ID" ]] || export CUDA_VISIBLE_DEVICES="$GPU_ID"
cd "$REPO_ROOT"

log() {
    if (( DRY_RUN )); then
        printf '%s\n' "$*"
    else
        printf '%s\n' "$*" | tee -a "$OUTPUT_DIR/experiment_log.txt"
    fi
}

if (( ! DRY_RUN )); then
    mkdir -p "$OUTPUT_DIR"
fi
task_config="$TASK"
task_args=()
steps=100000
task_lr=1e-3
ldru_dropout=0.25
case "$TASK" in
    d_n)
        task_config="d_${TASK_N}"
        task_args=(--n "$TASK_N")
        task_lr=1e-4
        if (( TASK_N >= 4 )); then steps=1000000; fi
        ;;
    n_prefix_symbols)
        task_config="p${TASK_N}_s${NUM_SYMBOLS}"
        task_args=(--n "$TASK_N" --num_symbols "$NUM_SYMBOLS")
        ;;
    modular_arithmetic)
        task_args=(--mod 5)
        steps=1000000
        ldru_dropout=0.1
        ;;
    even_pairs|parity_check|cycle_navigation)
        ldru_dropout=0.1
        ;;
esac
log "Task=$task_config models=${MODELS[*]} seeds=${SEEDS[*]} GPU=${CUDA_VISIBLE_DEVICES:-inherited/default}"
completed=0
failed=0
total=$((${#MODELS[@]} * ${#SEEDS[@]}))

for model in "${MODELS[@]}"; do
    architecture="$model"
    lr="$task_lr"
    embedding_dim=256
    num_layers=1
    dropout_prob=0.0
    model_args=()
    case "$model" in
        ldru|rt_ldru)
            embedding_dim=64
            dropout_prob="$ldru_dropout"
            ;;
        rnn|lstm) ;;
        s5) num_layers=2; dropout_prob=0.1 ;;
        sdssm) lr=1e-4; model_args=(--num_t_matrices 8) ;;
        regulargpt)
            architecture=transformer_encoder
            lr=1e-4
            num_layers=0
            model_args=(--num_heads 8 --chunk_size 2 --thickness 1 --share_weight true)
            ;;
        transformer/*)
            architecture=transformer_encoder
            embedding_dim=64
            num_layers=5
            dropout_prob=0.1
            model_args=(--num_heads 8)
            case "$model" in
                transformer/alibi) model_args+=(--positional_encodings ALIBI) ;;
                transformer/randomized_rope) model_args+=(--positional_encodings NOISY_ROTARY) ;;
            esac
            ;;
    esac
    for seed in "${SEEDS[@]}"; do
        run_dir="$OUTPUT_DIR/$task_config/$model/seed$seed"
        cmd=("$PYTHON_BIN" -u -m mlp_ldru.training.example
            --task "$TASK" "${task_args[@]}" --seed "$seed" --architecture "$architecture"
            --lr "$lr" --steps "$steps" --batch_size 256 --sequence_length 40
            --embedding_dim "$embedding_dim" --num_layers "$num_layers"
            --dropout_prob "$dropout_prob" --optimizer amsgrad
            --max_range_test_length 500 --l2_lambda 0.0 "${model_args[@]}" "${EXTRA_ARGS[@]}"
            --save --save-path "$run_dir")
        log "[$((completed + failed + 1))/$total] model=$model seed=$seed"
        printf -v command_text '%q ' "${cmd[@]}"
        log "$command_text > $(printf '%q' "$run_dir/run.out") 2> $(printf '%q' "$run_dir/run.err")"
        if (( DRY_RUN )); then
            completed=$((completed + 1))
            continue
        fi
        mkdir -p "$run_dir"
        if "${cmd[@]}" > "$run_dir/run.out" 2> "$run_dir/run.err"; then
            completed=$((completed + 1))
            log "Completed: model=$model seed=$seed output=$run_dir"
        else
            exit_code=$?
            failed=$((failed + 1))
            log "Failed: model=$model seed=$seed exit_code=$exit_code stderr=$run_dir/run.err"
        fi
    done
done

log "Finished: completed=$completed failed=$failed total=$total dry_run=$DRY_RUN"
(( failed == 0 ))
