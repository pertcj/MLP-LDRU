#!/usr/bin/env bash
# Run a paper task family through the shared single-task presets.
set -uo pipefail

architecture="$1"
family="$2"
shift 2
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/../../.." && pwd)"
output_dir="$repo_root/outputs/rq1/a/$architecture/$family"

case "$family" in
    deletang)
        configurations=(even_pairs modular_arithmetic parity_check cycle_navigation)
        ;;
    bhattamishra)
        configurations=(abab_star aa_bb_cc_dd_ee ab_star_d_bc_star abc_star_a_c_star)
        ;;
    d_n)
        configurations=("d_n 2" "d_n 3" "d_n 4" "d_n 6" "d_n 8" "d_n 12")
        ;;
    prefix)
        configurations=("n_prefix_symbols 1 2" "n_prefix_symbols 2 2" "n_prefix_symbols 4 2"
                        "n_prefix_symbols 1 4" "n_prefix_symbols 2 4" "n_prefix_symbols 4 4")
        ;;
    tomita)
        configurations=(tomita_3 tomita_4 tomita_5 tomita_6 tomita_7)
        ;;
    *)
        echo "Unknown RQ1a family: $family" >&2
        exit 1
        ;;
esac

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    echo "Runs RQ1a $family with $architecture. The following options apply to each task."
    exec "$script_dir/train_task.sh" --help
fi

failed=0
for configuration in "${configurations[@]}"; do
    read -r task n symbols <<< "$configuration"
    task_options=(--task "$task")
    if [[ -n "$n" ]]; then task_options+=(--n "$n"); fi
    if [[ -n "$symbols" ]]; then task_options+=(--num-symbols "$symbols"); fi
    "$script_dir/train_task.sh" "${task_options[@]}" --output-dir "$output_dir" --models "$architecture" "$@" || failed=1
done
exit "$failed"
