#!/bin/bash

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

DEFAULT_ARCHITECTURES=(
    "ldru"
    "rnn"
    "lstm"
    "transformer/nope"
    "transformer/alibi"
    "transformer/randomized_rope"
    "regulargpt"
    "s5"
    "sdssm"
    "gated_deltanet"
    "kda"
    "bbt-grc"
)
DEFAULT_FAMILIES=("d_n" "deletang" "bhattamishra" "prefix" "tomita")

GPU_ID=""
PYTHON_BIN=""
ARCHITECTURES=("${DEFAULT_ARCHITECTURES[@]}")
FAMILIES=("${DEFAULT_FAMILIES[@]}")
SKIP_PYTORCH=0
CONTINUE_ON_ERROR=0
SPLIT_RESULT=()

usage() {
    echo "Usage: $0 [options]"
    echo
    echo "Runs the full RQ1a regular-language experiment matrix."
    echo
    echo "Options:"
    echo "  --gpu GPU_ID              Set CUDA_VISIBLE_DEVICES for each child script."
    echo "  --python PYTHON           Python executable passed to each child script."
    echo "  --architectures LIST      Space- or comma-separated architecture subset."
    echo "  --families LIST           Space- or comma-separated task-family subset."
    echo "  --skip-pytorch            Skip gated_deltanet, kda, and bbt-grc."
    echo "  --continue-on-error       Continue after a child script failure."
    echo "  -h, --help                Show this help."
    echo
    echo "Architectures:"
    echo "  ${DEFAULT_ARCHITECTURES[*]}"
    echo
    echo "Families:"
    echo "  ${DEFAULT_FAMILIES[*]}"
}

split_csv_or_space() {
    local raw="$1"
    raw="${raw//,/ }"
    read -r -a SPLIT_RESULT <<< "$raw"
}

is_supported_architecture() {
    case "$1" in
        ldru|rnn|lstm|transformer/nope|transformer/alibi|transformer/randomized_rope|regulargpt|s5|sdssm|gated_deltanet|kda|bbt-grc)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

is_supported_family() {
    case "$1" in
        d_n|deletang|bhattamishra|prefix|tomita)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

is_pytorch_architecture() {
    case "$1" in
        gated_deltanet|kda|bbt-grc)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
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
        --architectures)
            split_csv_or_space "$2"
            ARCHITECTURES=("${SPLIT_RESULT[@]}")
            shift 2
            ;;
        --families)
            split_csv_or_space "$2"
            FAMILIES=("${SPLIT_RESULT[@]}")
            shift 2
            ;;
        --skip-pytorch)
            SKIP_PYTORCH=1
            shift
            ;;
        --continue-on-error)
            CONTINUE_ON_ERROR=1
            shift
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

RUN_ARCHITECTURES=()
for architecture in "${ARCHITECTURES[@]}"; do
    if ! is_supported_architecture "$architecture"; then
        echo "Unknown architecture: $architecture" >&2
        usage >&2
        exit 1
    fi
    if [ "$SKIP_PYTORCH" -eq 1 ] && is_pytorch_architecture "$architecture"; then
        continue
    fi
    RUN_ARCHITECTURES+=("$architecture")
done

RUN_FAMILIES=()
for family in "${FAMILIES[@]}"; do
    if ! is_supported_family "$family"; then
        echo "Unknown family: $family" >&2
        usage >&2
        exit 1
    fi
    RUN_FAMILIES+=("$family")
done

if [ "${#RUN_ARCHITECTURES[@]}" -eq 0 ]; then
    echo "No architectures selected." >&2
    exit 1
fi

if [ "${#RUN_FAMILIES[@]}" -eq 0 ]; then
    echo "No task families selected." >&2
    exit 1
fi

missing=0
for architecture in "${RUN_ARCHITECTURES[@]}"; do
    for family in "${RUN_FAMILIES[@]}"; do
        script_path="$SCRIPT_DIR/$architecture/$family.sh"
        if [ ! -f "$script_path" ]; then
            echo "Missing child script: $script_path" >&2
            missing=1
        fi
    done
done

if [ "$missing" -ne 0 ]; then
    exit 1
fi

cd "$REPO_ROOT"

TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
RUN_LOG_DIR="$REPO_ROOT/outputs/rq1/a/run_all"
RUN_LOG="$RUN_LOG_DIR/run_all_${TIMESTAMP}.log"
mkdir -p "$RUN_LOG_DIR"

child_args=()
if [ -n "$GPU_ID" ]; then
    child_args+=(--gpu "$GPU_ID")
fi
if [ -n "$PYTHON_BIN" ]; then
    child_args+=(--python "$PYTHON_BIN")
fi

total=$((${#RUN_ARCHITECTURES[@]} * ${#RUN_FAMILIES[@]}))
current=0
completed=0
failed=0

{
    echo "RQ1a full-sweep runner"
    echo "Architectures: ${RUN_ARCHITECTURES[*]}"
    echo "Families: ${RUN_FAMILIES[*]}"
    echo "Total child scripts: $total"
    echo "Continue on error: $CONTINUE_ON_ERROR"
    if [ -n "$GPU_ID" ]; then
        echo "GPU: $GPU_ID"
    fi
    if [ -n "$PYTHON_BIN" ]; then
        echo "Python: $PYTHON_BIN"
    fi
    echo
} | tee "$RUN_LOG"

for architecture in "${RUN_ARCHITECTURES[@]}"; do
    for family in "${RUN_FAMILIES[@]}"; do
        current=$((current + 1))
        script_path="$SCRIPT_DIR/$architecture/$family.sh"
        script_rel="${script_path#$REPO_ROOT/}"

        echo "[$current/$total] Running $script_rel ${child_args[*]}" | tee -a "$RUN_LOG"
        bash "$script_path" "${child_args[@]}"
        exit_code=$?

        if [ "$exit_code" -eq 0 ]; then
            completed=$((completed + 1))
            echo "  completed: $script_rel" | tee -a "$RUN_LOG"
        else
            failed=$((failed + 1))
            echo "  failed: $script_rel exit_code=$exit_code" | tee -a "$RUN_LOG"
            if [ "$CONTINUE_ON_ERROR" -eq 0 ]; then
                echo "Stopping after first failure. Use --continue-on-error to keep running." | tee -a "$RUN_LOG"
                exit "$exit_code"
            fi
        fi
        echo | tee -a "$RUN_LOG"
    done
done

{
    echo "Summary"
    echo "Completed: $completed"
    echo "Failed: $failed"
    echo "Total scheduled: $total"
    echo "Run log: $RUN_LOG"
} | tee -a "$RUN_LOG"

if [ "$failed" -gt 0 ]; then
    exit 1
fi
