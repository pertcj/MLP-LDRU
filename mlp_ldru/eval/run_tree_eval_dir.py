#!/usr/bin/env python3
"""Run tree-shape evaluation over a directory of saved LDRU models."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlp_ldru.training import constants

from mlp_ldru.eval import tree_eval_core as core


TaskSpec = Tuple[str, Dict[str, Any]]


TASK_ALIASES = {
    "CycleNavigation": ("cycle_navigation", {}),
    "cycle_navigation": ("cycle_navigation", {}),
    "ParityCheck": ("parity_check", {}),
    "parity_check": ("parity_check", {}),
    "EvenPairs": ("even_pairs", {}),
    "even_pairs": ("even_pairs", {}),
    "ModularArithmetic": ("modular_arithmetic", {}),
    "modular_arithmetic": ("modular_arithmetic", {}),
    "Tomita1": ("tomita_1", {}),
    "Tomita3": ("tomita_3", {}),
    "Tomita4": ("tomita_4", {}),
    "Tomita5": ("tomita_5", {}),
    "Tomita6": ("tomita_6", {}),
    "Tomita7": ("tomita_7", {}),
    "tomita_1": ("tomita_1", {}),
    "tomita_3": ("tomita_3", {}),
    "tomita_4": ("tomita_4", {}),
    "tomita_5": ("tomita_5", {}),
    "tomita_6": ("tomita_6", {}),
    "tomita_7": ("tomita_7", {}),
    "AB_star_D_BC_star": ("ab_star_d_bc_star", {}),
    "ab_star_d_bc_star": ("ab_star_d_bc_star", {}),
    "ABC_star_A_C_star": ("abc_star_a_c_star", {}),
    "abc_star_a_c_star": ("abc_star_a_c_star", {}),
    "ABAB_star": ("abab_star", {}),
    "abab_star": ("abab_star", {}),
    "AA_BB_CC_DD_EE": ("aa_bb_cc_dd_ee", {}),
    "aa_bb_cc_dd_ee": ("aa_bb_cc_dd_ee", {}),
}


def _camel_to_snake(value: str) -> str:
    first = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", value)
    return re.sub("([a-z0-9])([A-Z])", r"\1_\2", first).lower()


def infer_task_from_filename(filename: str) -> TaskSpec:
    stem = Path(filename).stem
    for alias in sorted(TASK_ALIASES, key=len, reverse=True):
        if stem == alias or stem.startswith(f"{alias}_"):
            return TASK_ALIASES[alias]

    parts = stem.split("_")
    head = parts[0]

    d_match = re.fullmatch(r"D(\d+)", head)
    if d_match:
        return "d_n", {"n": int(d_match.group(1))}
    if head == "D" and len(parts) >= 2 and parts[1].isdigit():
        return "d_n", {"n": int(parts[1])}

    p_match = re.fullmatch(r"P(\d+)-(\d+)", head)
    if p_match:
        return "n_prefix_symbols", {
            "prefix_length": int(p_match.group(1)),
            "num_symbols": int(p_match.group(2)),
        }
    if head == "P" and len(parts) >= 3 and parts[1].isdigit() and parts[2].isdigit():
        return "n_prefix_symbols", {
            "prefix_length": int(parts[1]),
            "num_symbols": int(parts[2]),
        }

    snake_head = _camel_to_snake(head)
    if snake_head in constants.TASK_BUILDERS:
        return snake_head, {}

    raise ValueError(
        f"Could not infer task from '{filename}'. Expected prefixes like "
        "CycleNavigation, ParityCheck, EvenPairs, AB_star_D_BC_star, "
        "ABC_star_A_C_star, D4, or P1-2."
    )


def infer_training_metadata_from_filename(filename: str) -> Dict[str, Optional[int]]:
    parts = Path(filename).stem.split("_")
    metadata: Dict[str, Optional[int]] = {
        "training_max_seq_len": None,
        "training_seed": None,
    }
    for part in parts:
        seq_match = re.fullmatch(r"seq(\d+)", part)
        if seq_match:
            metadata["training_max_seq_len"] = int(seq_match.group(1))
            continue
        seed_match = re.fullmatch(r"s(\d+)", part)
        if seed_match:
            metadata["training_seed"] = int(seed_match.group(1))
    return metadata


def _parse_task_kwargs(value: Optional[str]) -> Dict[str, Any]:
    if value is None or value == "":
        return {}
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("--task-kwargs must be a JSON object.")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be >= 1")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run scripted tree-shape evaluation over a model directory."
    )
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--activation", required=True, choices=("relu", "silu"))
    parser.add_argument("--pattern", default="*.pkl")
    parser.add_argument(
        "--operator", default="auto", choices=("auto", *core.OPERATOR_CLASSES)
    )
    parser.add_argument("--task", choices=sorted(constants.TASK_BUILDERS), default=None)
    parser.add_argument("--task-kwargs", default=None, help="JSON object, e.g. '{\"n\": 2}'.")
    parser.add_argument("--max-seq-len", type=_positive_int, default=500)
    parser.add_argument("--total-batch-size", type=_positive_int, default=512)
    parser.add_argument("--sub-batch-size", type=_positive_int, default=64)
    parser.add_argument("--num-random-trees", type=_positive_int, default=8)
    parser.add_argument(
        "--tree-modes",
        default=",".join(core.DEFAULT_TREE_MODES),
        help=(
            "Comma-separated tree modes to evaluate. Valid modes: "
            f"{', '.join(core.VALID_TREE_MODES)}."
        ),
    )
    parser.add_argument(
        "--bucket-by-padded-length",
        action="store_true",
        help="Forward bucketed sampled evaluation to each model run.",
    )
    parser.add_argument("--max-bucket-examples", type=_positive_int, default=1024)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--range-eval-seed", type=int, default=1)
    parser.add_argument("--limit", type=_positive_int, default=None)
    parser.add_argument("--max-workers", type=_positive_int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def _summarize_result(
    output_path: Path,
    training_metadata: Optional[Dict[str, Optional[int]]] = None,
) -> Dict[str, Any]:
    data = json.loads(output_path.read_text(encoding="utf-8"))
    by_length = {
        str(length): value
        for length, value in sorted(
            data["by_length"].items(), key=lambda item: int(item[0])
        )
    }
    rows = list(by_length.values())
    metrics = tuple(key for key in rows[0] if key != "num_examples")
    return {
        "model": data["model"],
        "config": data["config"],
        "training_metadata_from_filename": training_metadata,
        "num_lengths": len(rows),
        "by_length": by_length,
        "aggregated_across_lengths": {
            "mean": {
                metric: sum(row[metric] for row in rows) / len(rows)
                for metric in metrics
            },
            "min": {metric: min(row[metric] for row in rows) for metric in metrics},
            "max": {metric: max(row[metric] for row in rows) for metric in metrics},
        },
    }


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(core.json_dumps_stable(payload), encoding="utf-8")


def _status_path_for(output_path: Path) -> Path:
    return output_path.with_suffix(".status.json")


def _existing_result_matches(
    output_path: Path,
    *,
    args: argparse.Namespace,
    task_name: str,
    task_kwargs: Dict[str, Any],
) -> Tuple[bool, Optional[str]]:
    try:
        data = json.loads(output_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"could not read existing output: {exc}"

    config = data.get("config", {})
    expected = {
        "activation": args.activation,
        "operator": args.operator,
        "task": task_name,
        "task_kwargs": task_kwargs,
        "max_seq_len": args.max_seq_len,
        "total_batch_size": args.total_batch_size,
        "sub_batch_size": args.sub_batch_size,
        "num_random_trees": args.num_random_trees,
        "tree_modes": list(core.parse_tree_modes(args.tree_modes)),
        "bucket_by_padded_length": args.bucket_by_padded_length,
        "max_bucket_examples": args.max_bucket_examples,
        "seed": args.seed,
        "range_eval_seed": args.range_eval_seed,
    }
    for key, expected_value in expected.items():
        actual_value = config.get(key)
        if actual_value != expected_value:
            return (
                False,
                f"config mismatch for {key}: "
                f"existing={actual_value!r}, requested={expected_value!r}",
            )
    return True, None


def _build_summary(
    *,
    args: argparse.Namespace,
    model_dir: Path,
    output_dir: Path,
    xla_mem_fraction: float,
    results: List[Optional[Dict[str, Any]]],
) -> Dict[str, Any]:
    return {
        "config": {
            "model_dir": str(model_dir),
            "output_dir": str(output_dir),
            "pattern": args.pattern,
            "activation": args.activation,
            "operator": args.operator,
            "task": args.task,
            "task_kwargs": _parse_task_kwargs(args.task_kwargs),
            "max_seq_len": args.max_seq_len,
            "total_batch_size": args.total_batch_size,
            "sub_batch_size": args.sub_batch_size,
            "num_random_trees": args.num_random_trees,
            "tree_modes": list(core.parse_tree_modes(args.tree_modes)),
            "bucket_by_padded_length": args.bucket_by_padded_length,
            "max_bucket_examples": args.max_bucket_examples,
            "max_workers": args.max_workers,
            "xla_python_client_mem_fraction": xla_mem_fraction,
            "seed": args.seed,
            "range_eval_seed": args.range_eval_seed,
        },
        "results": [result for result in results if result is not None],
    }


def _write_summary(
    *,
    args: argparse.Namespace,
    model_dir: Path,
    output_dir: Path,
    xla_mem_fraction: float,
    results: List[Optional[Dict[str, Any]]],
) -> Dict[str, Any]:
    summary = _build_summary(
        args=args,
        model_dir=model_dir,
        output_dir=output_dir,
        xla_mem_fraction=xla_mem_fraction,
        results=results,
    )
    _write_json(output_dir / "summary.json", summary)
    return summary


def _run_evaluation(
    record: Dict[str, Any],
    cmd: List[str],
    output_path: Path,
    status_path: Path,
    training_metadata: Dict[str, Optional[int]],
    xla_mem_fraction: float,
) -> Dict[str, Any]:
    record["status"] = "running"
    _write_json(status_path, record)

    env = os.environ.copy()
    env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(xla_mem_fraction)
    try:
        completed = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            text=True,
            capture_output=True,
            check=False,
            env=env,
        )
    except Exception as exc:
        record["status"] = "runner_failed"
        record["error"] = str(exc)
        _write_json(status_path, record)
        return record

    record["xla_python_client_mem_fraction"] = xla_mem_fraction
    record["returncode"] = completed.returncode
    if completed.stdout:
        record["stdout"] = completed.stdout
    if completed.stderr:
        record["stderr"] = completed.stderr

    if completed.returncode == 0:
        try:
            record["summary"] = _summarize_result(
                output_path, training_metadata=training_metadata
            )
            record["status"] = "ok"
        except Exception as exc:
            record["status"] = "result_read_failed"
            record["summary_error"] = str(exc)
    else:
        record["status"] = "evaluation_failed"
    _write_json(status_path, record)
    return record


def main() -> None:
    args = parse_args()
    tree_modes = core.parse_tree_modes(args.tree_modes)
    # Workers run from REPO_ROOT; resolve CLI paths from the caller's directory.
    model_dir = Path(args.model_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    model_paths = sorted(model_dir.glob(args.pattern))
    if args.limit is not None:
        model_paths = model_paths[: args.limit]
    if not model_paths:
        raise FileNotFoundError(f"No models matched {model_dir / args.pattern}")

    xla_mem_fraction = 0.9 / args.max_workers
    results: List[Optional[Dict[str, Any]]] = []
    jobs = []
    runner = REPO_ROOT / "mlp_ldru" / "eval" / "run_tree_eval.py"
    task_kwargs_override = _parse_task_kwargs(args.task_kwargs)
    for model_path in model_paths:
        output_path = output_dir / f"{model_path.stem}_tree_eval.json"
        status_path = _status_path_for(output_path)
        record: Dict[str, Any] = {
            "model_path": str(model_path),
            "output_path": str(output_path),
            "status_path": str(status_path),
        }
        training_metadata = infer_training_metadata_from_filename(model_path.name)
        record["training_metadata_from_filename"] = training_metadata

        if args.task is not None:
            task_name = args.task
            task_kwargs = dict(task_kwargs_override)
            record["task_override"] = True
        else:
            try:
                task_name, task_kwargs = infer_task_from_filename(model_path.name)
                if args.task_kwargs is not None:
                    task_kwargs = dict(task_kwargs_override)
                    record["task_kwargs_override"] = True
                record["task"] = task_name
                record["task_kwargs"] = task_kwargs
            except Exception as exc:
                record["status"] = "task_inference_failed"
                record["error"] = str(exc)
                _write_json(status_path, record)
                results.append(record)
                if args.fail_fast:
                    raise
                continue
        record["task"] = task_name
        record["task_kwargs"] = task_kwargs

        if output_path.exists() and not args.overwrite:
            matches, mismatch_reason = _existing_result_matches(
                output_path,
                args=args,
                task_name=task_name,
                task_kwargs=task_kwargs,
            )
            if matches:
                record["status"] = "skipped_existing"
                try:
                    record["summary"] = _summarize_result(
                        output_path, training_metadata=training_metadata
                    )
                except Exception as exc:
                    record["summary_error"] = str(exc)
                _write_json(status_path, record)
                results.append(record)
                continue
            record["stale_existing_output_reason"] = mismatch_reason

        cmd = [
            sys.executable,
            str(runner),
            "--model-path",
            str(model_path),
            "--activation",
            args.activation,
            "--operator",
            args.operator,
            "--task",
            task_name,
            "--task-kwargs",
            json.dumps(task_kwargs, sort_keys=True),
            "--max-seq-len",
            str(args.max_seq_len),
            "--total-batch-size",
            str(args.total_batch_size),
            "--sub-batch-size",
            str(args.sub_batch_size),
            "--num-random-trees",
            str(args.num_random_trees),
            "--tree-modes",
            ",".join(tree_modes),
            "--seed",
            str(args.seed),
            "--range-eval-seed",
            str(args.range_eval_seed),
            "--output",
            str(output_path),
        ]
        if args.bucket_by_padded_length:
            cmd.append("--bucket-by-padded-length")
            cmd.extend(["--max-bucket-examples", str(args.max_bucket_examples)])

        record["cmd"] = cmd
        record["status"] = "queued"
        _write_json(status_path, record)
        results.append(None)
        jobs.append(
            (len(results) - 1, record, cmd, output_path, status_path, training_metadata)
        )

    _write_summary(
        args=args,
        model_dir=model_dir,
        output_dir=output_dir,
        xla_mem_fraction=xla_mem_fraction,
        results=results,
    )

    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {}
        for idx, record, cmd, output_path, status_path, training_metadata in jobs:
            future = executor.submit(
                _run_evaluation,
                record,
                cmd,
                output_path,
                status_path,
                training_metadata,
                xla_mem_fraction,
            )
            futures[future] = (idx, record, status_path)
        for future in as_completed(futures):
            idx, record, status_path = futures[future]
            try:
                results[idx] = future.result()
            except Exception as exc:
                record["status"] = "runner_exception"
                record["error"] = str(exc)
                results[idx] = record
                _write_json(status_path, record)
            _write_summary(
                args=args,
                model_dir=model_dir,
                output_dir=output_dir,
                xla_mem_fraction=xla_mem_fraction,
                results=results,
            )
            if args.fail_fast and results[idx].get("status") != "ok":
                for pending in futures:
                    pending.cancel()
                break

    summary = _write_summary(
        args=args,
        model_dir=model_dir,
        output_dir=output_dir,
        xla_mem_fraction=xla_mem_fraction,
        results=results,
    )
    print(core.json_dumps_stable(summary), end="")


if __name__ == "__main__":
    main()
