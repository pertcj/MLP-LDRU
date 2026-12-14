#!/bin/bash

set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

TRAIN_ROOT="$REPO_ROOT/train_data"
EVAL_ROOT="$REPO_ROOT/eval_data"
FAMILIES=("deletang" "bhattamishra" "d_n" "prefix" "tomita")
TASKS=()
USE_EXPLICIT_TASKS=0

TRAIN_SEED=0
EVAL_SEED=1
SHARD_STEPS=100000
BATCH_SIZE=256
MAX_LENGTH=40
EVAL_MAX_LENGTH=500
EVAL_TOTAL_BATCH_SIZE=512
EVAL_SUB_BATCH_SIZE=64

DEFAULT_STEPS=100000
LARGE_STEPS=1000000

NO_EVAL_GENERATION=0
OVERWRITE=0
DRY_RUN=0

DELETANG_TASKS=("even_pairs" "modular_arithmetic" "parity_check" "cycle_navigation")
BHATTAMISHRA_TASKS=("abab_star" "aa_bb_cc_dd_ee" "ab_star_d_bc_star" "abc_star_a_c_star")
DN_TASKS=("d_2" "d_3" "d_4" "d_6" "d_8" "d_12")
PREFIX_TASKS=("p1_s2" "p2_s2" "p4_s2" "p1_s4" "p2_s4" "p4_s4")
TOMITA_TASKS=("tomita_3" "tomita_4" "tomita_5" "tomita_6" "tomita_7")

REQUESTED_TASKS=()
SPLIT_RESULT=()

TRAIN_COMPLETED=()
TRAIN_SKIPPED=()
TRAIN_FAILED=()
EVAL_COMPLETED=()
EVAL_SKIPPED=()
EVAL_FAILED=()

usage() {
    cat <<EOF
Usage: $0 [options]

Generate PyTorch baseline datasets for RQ1a.

By default this creates both training shards and evaluation datasets:
  train_data/<task>/
  eval_data/<task>/

Options:
  --train-root DIR             Training data root. Default: $TRAIN_ROOT
  --eval-root DIR              Evaluation data root. Default: $EVAL_ROOT
  --families LIST              Space- or comma-separated family list.
                               Default: ${FAMILIES[*]}
  --tasks LIST                 Space- or comma-separated task list. Overrides --families.
  --seed N                     Training stream seed. Default: $TRAIN_SEED
  --eval-seed N                Evaluation data seed. Default: $EVAL_SEED
  --shard-steps N              Training stream steps per shard. Default: $SHARD_STEPS
  --batch-size N               Training stream batch size. Default: $BATCH_SIZE
  --max-length N               Training stream max length. Default: $MAX_LENGTH
  --eval-max-length N          Evaluation max length. Default: $EVAL_MAX_LENGTH
  --no-eval-generation         Generate training data only.
  --overwrite                  Regenerate existing task directories.
  --dry-run                    Print commands without generating data.
  -h, --help                   Show this help.

Supported families:
  deletang bhattamishra d_n prefix tomita

Supported tasks:
  ${DELETANG_TASKS[*]}
  ${BHATTAMISHRA_TASKS[*]}
  ${DN_TASKS[*]}
  ${PREFIX_TASKS[*]}
  ${TOMITA_TASKS[*]}
EOF
}

print_info() {
    printf '[INFO] %s\n' "$1"
}

print_warn() {
    printf '[WARN] %s\n' "$1"
}

print_error() {
    printf '[ERROR] %s\n' "$1" >&2
}

split_csv_or_space() {
    local raw="$1"
    raw="${raw//,/ }"
    read -r -a SPLIT_RESULT <<< "$raw"
}

is_supported_family() {
    case "$1" in
        deletang|bhattamishra|d_n|prefix|tomita)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

is_supported_task() {
    case "$1" in
        even_pairs|modular_arithmetic|parity_check|cycle_navigation|\
abab_star|aa_bb_cc_dd_ee|ab_star_d_bc_star|abc_star_a_c_star|\
d_2|d_3|d_4|d_6|d_8|d_12|\
p1_s2|p2_s2|p4_s2|p1_s4|p2_s4|p4_s4|\
tomita_3|tomita_4|tomita_5|tomita_6|tomita_7)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

add_task_once() {
    local candidate="$1"
    local existing
    for existing in "${REQUESTED_TASKS[@]}"; do
        if [ "$existing" = "$candidate" ]; then
            return 0
        fi
    done
    REQUESTED_TASKS+=("$candidate")
}

add_family_tasks() {
    local family="$1"
    local task

    case "$family" in
        deletang)
            for task in "${DELETANG_TASKS[@]}"; do add_task_once "$task"; done
            ;;
        bhattamishra)
            for task in "${BHATTAMISHRA_TASKS[@]}"; do add_task_once "$task"; done
            ;;
        d_n)
            for task in "${DN_TASKS[@]}"; do add_task_once "$task"; done
            ;;
        prefix)
            for task in "${PREFIX_TASKS[@]}"; do add_task_once "$task"; done
            ;;
        tomita)
            for task in "${TOMITA_TASKS[@]}"; do add_task_once "$task"; done
            ;;
    esac
}

quote_command() {
    local arg
    printf '  '
    for arg in "$@"; do
        printf '%q ' "$arg"
    done
    printf '\n'
}

has_training_dataset() {
    local task_dir="$1"
    local shard_dir

    [ -d "$task_dir" ] || return 1

    for shard_dir in "$task_dir"/*; do
        [ -d "$shard_dir" ] || continue
        if [ -f "$shard_dir/meta.json" ] && [ -f "$shard_dir/data.npz" ]; then
            return 0
        fi
    done

    return 1
}

has_eval_dataset() {
    local task_dir="$1"
    [ -f "$task_dir/data.npz" ] && [ -f "$task_dir/meta.json" ]
}

safe_clear_dir() {
    local dir="$1"

    if [ -z "$dir" ] || [ "$dir" = "/" ]; then
        print_error "Refusing to clear unsafe directory: '$dir'"
        return 1
    fi

    if [ -d "$dir" ]; then
        rm -rf "$dir"
    fi

    return 0
}

configure_task() {
    local task="$1"
    local rest
    local prefix_length
    local num_symbols
    local n

    GEN_TASK="$task"
    GEN_KWARGS="{}"
    TRAIN_STEPS="$DEFAULT_STEPS"

    case "$task" in
        modular_arithmetic)
            TRAIN_STEPS="$LARGE_STEPS"
            ;;
        d_*)
            n="${task#d_}"
            GEN_TASK="d_n"
            GEN_KWARGS="{\"n\": ${n}}"
            case "$task" in
                d_4|d_6|d_8|d_12)
                    TRAIN_STEPS="$LARGE_STEPS"
                    ;;
            esac
            ;;
        p*_s*)
            rest="${task#p}"
            prefix_length="${rest%%_s*}"
            num_symbols="${rest##*_s}"
            GEN_TASK="n_prefix_symbols"
            GEN_KWARGS="{\"prefix_length\": ${prefix_length}, \"num_symbols\": ${num_symbols}}"
            ;;
    esac
}

validate_training_dataset() {
    local task_dir="$1"

    python - "$task_dir" <<'PY'
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
if not root.is_dir():
    raise SystemExit(f"missing training directory: {root}")

shards = sorted(
    path for path in root.iterdir()
    if path.is_dir() and (path / "meta.json").is_file() and (path / "data.npz").is_file()
)
if not shards:
    raise SystemExit(f"no training shards with meta.json and data.npz under {root}")

for shard in shards:
    if not (shard / "meta.json").is_file():
        raise SystemExit(f"missing meta.json in {shard}")
    if not (shard / "data.npz").is_file():
        raise SystemExit(f"missing data.npz in {shard}")

sample = np.load(shards[0] / "data.npz")
if "input" not in sample.files:
    raise SystemExit(f"missing input array in {shards[0] / 'data.npz'}")
if "output" not in sample.files:
    raise SystemExit(f"missing output array in {shards[0] / 'data.npz'}")

x = sample["input"]
y = sample["output"]
if x.ndim != 2:
    raise SystemExit(f"expected training input rank 2, got shape {x.shape}")
if y.ndim != 1:
    raise SystemExit(f"expected training output rank 1, got shape {y.shape}")
if not np.issubdtype(x.dtype, np.integer):
    raise SystemExit(f"expected integer training input dtype, got {x.dtype}")
if not np.issubdtype(y.dtype, np.integer):
    raise SystemExit(f"expected integer training output dtype, got {y.dtype}")
PY
}

validate_eval_dataset() {
    local task_dir="$1"
    local expected_max_length="$2"

    python - "$task_dir" "$expected_max_length" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
expected_max_length = int(sys.argv[2])
data_path = root / "data.npz"
meta_path = root / "meta.json"

if not data_path.is_file():
    raise SystemExit(f"missing eval data file: {data_path}")
if not meta_path.is_file():
    raise SystemExit(f"missing eval metadata file: {meta_path}")

data = np.load(data_path)
if "input" not in data.files:
    raise SystemExit(f"missing input array in {data_path}")
if "output" not in data.files:
    raise SystemExit(f"missing output array in {data_path}")

x = data["input"]
y = data["output"]
if x.ndim != 2:
    raise SystemExit(f"expected eval input rank 2, got shape {x.shape}")
if y.ndim != 1:
    raise SystemExit(f"expected eval output rank 1, got shape {y.shape}")
if not np.issubdtype(x.dtype, np.integer):
    raise SystemExit(f"expected integer eval input dtype, got {x.dtype}")
if not np.issubdtype(y.dtype, np.integer):
    raise SystemExit(f"expected integer eval output dtype, got {y.dtype}")

with meta_path.open("r", encoding="utf-8") as handle:
    meta = json.load(handle)

if meta.get("max_test_length") != expected_max_length:
    raise SystemExit(
        f"expected max_test_length={expected_max_length}, got {meta.get('max_test_length')}"
    )
PY
}

run_training_generation() {
    local task="$1"
    local train_dir="$TRAIN_ROOT/$task"

    configure_task "$task"

    if [ "$OVERWRITE" -eq 0 ] && has_training_dataset "$train_dir"; then
        print_info "Skipping training data for $task: existing shards found."
        TRAIN_SKIPPED+=("$task")
        return 0
    fi

    local cmd=(
        python -m mlp_ldru.training.generate_torch_data
        --task "$GEN_TASK"
        --output-dir "$train_dir"
        --stream-mode
        --stream-steps "$TRAIN_STEPS"
        --stream-batch-size "$BATCH_SIZE"
        --max-stream-length "$MAX_LENGTH"
        --stream-shard-steps "$SHARD_STEPS"
        --seed "$TRAIN_SEED"
        --task-kwargs "$GEN_KWARGS"
    )

    print_info "Generating training data for $task."
    if [ "$DRY_RUN" -eq 1 ]; then
        quote_command "${cmd[@]}"
        TRAIN_COMPLETED+=("$task")
        return 0
    fi

    if [ "$OVERWRITE" -eq 1 ]; then
        if ! safe_clear_dir "$train_dir"; then
            TRAIN_FAILED+=("$task")
            return 1
        fi
    fi

    if ! "${cmd[@]}"; then
        print_error "Training data generation failed for $task."
        TRAIN_FAILED+=("$task")
        return 1
    fi

    if ! validate_training_dataset "$train_dir"; then
        print_error "Training data validation failed for $task."
        TRAIN_FAILED+=("$task")
        return 1
    fi

    TRAIN_COMPLETED+=("$task")
    return 0
}

run_eval_generation() {
    local task="$1"
    local eval_dir="$EVAL_ROOT/$task"

    configure_task "$task"

    if [ "$OVERWRITE" -eq 0 ] && has_eval_dataset "$eval_dir"; then
        print_info "Skipping eval data for $task: existing data.npz and meta.json found."
        EVAL_SKIPPED+=("$task")
        return 0
    fi

    local cmd=(
        python -m mlp_ldru.training.generate_torch_data
        --task "$GEN_TASK"
        --output-dir "$eval_dir"
        --max-length "$EVAL_MAX_LENGTH"
        --total-batch-size "$EVAL_TOTAL_BATCH_SIZE"
        --sub-batch-size "$EVAL_SUB_BATCH_SIZE"
        --seed "$EVAL_SEED"
        --task-kwargs "$GEN_KWARGS"
    )

    print_info "Generating eval data for $task."
    if [ "$DRY_RUN" -eq 1 ]; then
        quote_command "${cmd[@]}"
        EVAL_COMPLETED+=("$task")
        return 0
    fi

    if [ "$OVERWRITE" -eq 1 ]; then
        if ! safe_clear_dir "$eval_dir"; then
            EVAL_FAILED+=("$task")
            return 1
        fi
    fi

    if ! "${cmd[@]}"; then
        print_error "Eval data generation failed for $task."
        EVAL_FAILED+=("$task")
        return 1
    fi

    if ! validate_eval_dataset "$eval_dir" "$EVAL_MAX_LENGTH"; then
        print_error "Eval data validation failed for $task."
        EVAL_FAILED+=("$task")
        return 1
    fi

    EVAL_COMPLETED+=("$task")
    return 0
}

print_group() {
    local label="$1"
    shift
    local values=("$@")

    printf '%s: %d' "$label" "${#values[@]}"
    if [ "${#values[@]}" -gt 0 ]; then
        printf ' (%s)' "${values[*]}"
    fi
    printf '\n'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --train-root)
            TRAIN_ROOT="$2"
            shift 2
            ;;
        --eval-root)
            EVAL_ROOT="$2"
            shift 2
            ;;
        --families)
            split_csv_or_space "$2"
            FAMILIES=("${SPLIT_RESULT[@]}")
            shift 2
            ;;
        --tasks)
            split_csv_or_space "$2"
            TASKS=("${SPLIT_RESULT[@]}")
            USE_EXPLICIT_TASKS=1
            shift 2
            ;;
        --seed)
            TRAIN_SEED="$2"
            shift 2
            ;;
        --eval-seed)
            EVAL_SEED="$2"
            shift 2
            ;;
        --shard-steps)
            SHARD_STEPS="$2"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --max-length)
            MAX_LENGTH="$2"
            shift 2
            ;;
        --eval-max-length)
            EVAL_MAX_LENGTH="$2"
            shift 2
            ;;
        --no-eval-generation)
            NO_EVAL_GENERATION=1
            shift
            ;;
        --overwrite)
            OVERWRITE=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            usage >&2
            exit 1
            ;;
    esac
done

if [ "$USE_EXPLICIT_TASKS" -eq 1 ]; then
    for task in "${TASKS[@]}"; do
        if ! is_supported_task "$task"; then
            print_error "Unknown task: $task"
            usage >&2
            exit 1
        fi
        add_task_once "$task"
    done
else
    for family in "${FAMILIES[@]}"; do
        if ! is_supported_family "$family"; then
            print_error "Unknown family: $family"
            usage >&2
            exit 1
        fi
        add_family_tasks "$family"
    done
fi

if [ "${#REQUESTED_TASKS[@]}" -eq 0 ]; then
    print_error "No tasks selected."
    exit 1
fi

print_info "Repository root: $REPO_ROOT"
print_info "Training root: $TRAIN_ROOT"
if [ "$NO_EVAL_GENERATION" -eq 0 ]; then
    print_info "Evaluation root: $EVAL_ROOT"
else
    print_info "Evaluation generation disabled."
fi
print_info "Tasks: ${REQUESTED_TASKS[*]}"

for task in "${REQUESTED_TASKS[@]}"; do
    run_training_generation "$task"
    if [ "$NO_EVAL_GENERATION" -eq 0 ]; then
        run_eval_generation "$task"
    fi
done

echo
echo "Summary"
if [ "$DRY_RUN" -eq 1 ]; then
    print_group "Training planned" "${TRAIN_COMPLETED[@]}"
else
    print_group "Training completed" "${TRAIN_COMPLETED[@]}"
fi
print_group "Training skipped" "${TRAIN_SKIPPED[@]}"
print_group "Training failed" "${TRAIN_FAILED[@]}"

if [ "$NO_EVAL_GENERATION" -eq 0 ]; then
    if [ "$DRY_RUN" -eq 1 ]; then
        print_group "Eval planned" "${EVAL_COMPLETED[@]}"
    else
        print_group "Eval completed" "${EVAL_COMPLETED[@]}"
    fi
    print_group "Eval skipped" "${EVAL_SKIPPED[@]}"
    print_group "Eval failed" "${EVAL_FAILED[@]}"
fi

if [ "${#TRAIN_FAILED[@]}" -gt 0 ] || [ "${#EVAL_FAILED[@]}" -gt 0 ]; then
    exit 1
fi
