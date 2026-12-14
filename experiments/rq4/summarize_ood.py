"""Summarize the RQ4 bracketing evaluations over OOD lengths 41–500."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

TASKS = {
    "even_pairs", "modular_arithmetic", "parity_check", "cycle_navigation",
    "abab_star", "aa_bb_cc_dd_ee", "ab_star_d_bc_star", "abc_star_a_c_star",
    *(f"tomita_{n}" for n in (3, 4, 5, 6, 7)),
    *(f"d_n_{n}" for n in (2, 3, 4, 6, 8, 12)),
    *(f"n_prefix_symbols_{n}_{q}" for n in (1, 2, 4) for q in (2, 4)),
}
OPERATORS = ("ElementwiseSum", "LinearCat", "GatedSum", "GRC", "MLP")
BRACKETING_METRICS = {
    "balanced": "faithful_acc",
    "random": "random_acc",
    "sequential": "sequential_acc",
}
OOD_LENGTHS = set(range(41, 501))


def task_id(task, kwargs):
    if task == "d_n":
        return f"d_n_{kwargs['n']}"
    if task == "n_prefix_symbols":
        return f"n_prefix_symbols_{kwargs['prefix_length']}_{kwargs['num_symbols']}"
    return task


def read_scores(result_dir):
    scores = {}
    for source in ("operators", "mlp"):
        summary = json.loads((result_dir / source / "summary.json").read_text())
        for result in summary["results"]:
            path = result["model_path"]
            if result["status"] not in {"ok", "skipped_existing"} or "summary" not in result:
                raise ValueError(f"Missing successful evaluation for {path} ({result['status']})")
            details = result["summary"]
            metadata = result["training_metadata_from_filename"]
            config = details["config"]
            if (
                metadata["training_max_seq_len"] != 40
                or details["model"]["architecture"] != "ldru"
                or details["model"]["embedding_dim"] != 64
                or config["activation"] != "relu"
                or config["total_batch_size"] != 512
                or config["num_random_trees"] != 8
                or set(config["tree_modes"]) != BRACKETING_METRICS.keys()
            ):
                raise ValueError(f"Unexpected RQ4 training length, model, or evaluation settings for {path}")

            operator = details["model"]["operator"]
            task = task_id(result["task"], result["task_kwargs"])
            key = (operator, task, metadata["training_seed"])
            if key in scores:
                raise ValueError(f"Multiple checkpoints for {key}. Supply one checkpoint per run.")
            if (operator == "MLP") != (source == "mlp"):
                raise ValueError(f"Checkpoint {path} belongs in the other RQ4 model source")

            by_length = {
                int(length): metrics for length, metrics in details["by_length"].items()
                if int(length) in OOD_LENGTHS
            }
            if by_length.keys() != OOD_LENGTHS:
                raise ValueError(f"Incomplete OOD range for {path}")
            per_bracketing = {}
            for bracketing, metric in BRACKETING_METRICS.items():
                values = [metrics[metric] for metrics in by_length.values()]
                if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
                    raise ValueError(f"Invalid {bracketing} accuracy for {path}")
                per_bracketing[bracketing] = 100 * mean(values)
            scores[key] = per_bracketing

    expected = {(op, task, seed) for op in OPERATORS for task in TASKS for seed in range(3)}
    if scores.keys() != expected:
        missing = sorted(expected - scores.keys(), key=str)
        extra = sorted(scores.keys() - expected, key=str)
        raise ValueError(f"Expected 375 RQ4 runs. Missing {len(missing)} {missing[:5]}. Extra {extra[:5]}.")
    return scores


def write_summary(result_dir, scores):
    with (result_dir / "ood_by_task.tsv").open("w", newline="") as task_file, (
        result_dir / "ood_mean.tsv"
    ).open("w", newline="") as overall_file:
        tasks = csv.writer(task_file, delimiter="\t")
        overall = csv.writer(overall_file, delimiter="\t")
        tasks.writerow(("operator", "task", "bracketing", "seed0_accuracy_pct", "seed1_accuracy_pct",
                        "seed2_accuracy_pct", "mean_accuracy_pct", "std_accuracy_pct", "mean_error_pct"))
        overall.writerow(("operator", "bracketing", "mean_accuracy_pct", "mean_error_pct"))
        for operator in OPERATORS:
            for bracketing in BRACKETING_METRICS:
                task_means = []
                for task in sorted(TASKS):
                    accuracies = [scores[operator, task, seed][bracketing] for seed in range(3)]
                    average = mean(accuracies)
                    task_means.append(average)
                    tasks.writerow((operator, task, bracketing, *accuracies, average,
                                    stdev(accuracies), 100 - average))
                average = mean(task_means)
                overall.writerow((operator, bracketing, average, 100 - average))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path, help="Tree evaluation directory with operators/ and mlp/ summaries.")
    args = parser.parse_args()
    try:
        write_summary(args.result_dir, read_scores(args.result_dir))
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"RQ4 summary failed: {error}\n")
    print(f"RQ4 OOD summaries saved in {args.result_dir}")
