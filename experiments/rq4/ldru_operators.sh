#!/usr/bin/env bash
# Reproduce RQ4 using the four comparison operators and the RQ1a MLP checkpoints.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../.." && pwd)"
gpu_list="${CUDA_VISIBLE_DEVICES:-0}"
python_bin="${PYTHON:-python}"
results_dir="$repo_root/outputs/rq4/ldru_operators"
mlp_model_dir="$repo_root/outputs/rq1/a/ldru"
jobs_per_gpu=3
max_workers=4
eval_only=0
dry_run=0

usage() {
    cat <<EOF
Usage: $0 [options]

Train the four RQ4 comparison operators and evaluate them alongside the
RQ1a MLP checkpoints under balanced, random, and sequential bracketings.

  --gpu GPU_ID          GPU to use
  --gpus LIST           Comma-separated training GPUs. Evaluation uses the first.
  --python PYTHON       Python executable (default: $python_bin)
  --results-dir DIR     Training, evaluation, and summary outputs (default: $results_dir)
  --mlp-model-dir DIR   RQ1a MLP checkpoint directory (default: $mlp_model_dir)
  --jobs-per-gpu N      Concurrent training jobs per GPU (default: $jobs_per_gpu)
  --max-workers N       Concurrent evaluation jobs (default: $max_workers)
  --eval-only           Evaluate existing checkpoints
  --dry-run             Print the training and evaluation commands
EOF
}

while (( $# )); do
    case "$1" in
        --gpu|--gpus|--python|--results-dir|--mlp-model-dir|--jobs-per-gpu|--max-workers)
            if (( $# < 2 )) || [[ -z "$2" || "$2" == --* ]]; then
                printf 'Missing value for %s\n' "$1" >&2
                exit 2
            fi
            case "$1" in
                --gpu|--gpus) gpu_list="$2" ;;
                --python) python_bin="$2" ;;
                --results-dir) results_dir="$2" ;;
                --mlp-model-dir) mlp_model_dir="$2" ;;
                --jobs-per-gpu) jobs_per_gpu="$2" ;;
                --max-workers) max_workers="$2" ;;
            esac
            shift 2 ;;
        --eval-only) eval_only=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
done

[[ "$results_dir" == /* ]] || results_dir="$PWD/$results_dir"
[[ "$mlp_model_dir" == /* ]] || mlp_model_dir="$PWD/$mlp_model_dir"
if [[ "$python_bin" == */* && "$python_bin" != /* ]]; then python_bin="$PWD/$python_bin"; fi
if (( ! dry_run )) && [[ ! -d "$mlp_model_dir" ]]; then
    printf 'RQ1a MLP checkpoint directory is missing: %s\n' "$mlp_model_dir" >&2
    exit 1
fi
cd "$repo_root"

run() {
    if (( dry_run )); then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

if (( ! eval_only )); then
    training=("$script_dir/ablate_me.sh" --python "$python_bin" --gpus "$gpu_list"
              --jobs-per-gpu "$jobs_per_gpu" --results-dir "$results_dir")
    if (( dry_run )); then training+=(--dry-run); fi
    bash "${training[@]}"
fi

evaluate=("$script_dir/../rq2/run_tree_eval_dir.sh" --gpu "${gpu_list%%,*}" --python "$python_bin"
          --pattern '**/*.pkl' --activation relu --max-seq-len 500 --total-batch-size 512
          --tree-modes balanced,random,sequential --num-random-trees 8 --max-workers "$max_workers")
run "${evaluate[@]}" --model-dir "$results_dir" --output-dir "$results_dir/tree-eval/operators"
run "${evaluate[@]}" --model-dir "$mlp_model_dir" --operator MLP --output-dir "$results_dir/tree-eval/mlp"
run "$python_bin" "$script_dir/summarize_ood.py" "$results_dir/tree-eval"
