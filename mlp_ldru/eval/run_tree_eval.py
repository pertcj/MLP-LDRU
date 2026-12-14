#!/usr/bin/env python3
"""Run scripted LDRU tree-shape evaluation."""
import os
os.environ['JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS'] = '0'
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import jax

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlp_ldru.training import constants

from mlp_ldru.eval import tree_eval_core as core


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


def _resolve_lengths(
    *,
    requested_max: Optional[int],
    eval_data: Optional[Mapping[int, List[Mapping[str, Any]]]],
    metadata: Optional[Mapping[str, Any]],
) -> List[int]:
    if eval_data is not None:
        available = sorted(int(length) for length in eval_data)
        metadata_max = int(metadata.get("max_test_length", max(available))) if metadata else max(available)
        max_len = requested_max if requested_max is not None else metadata_max
        return [length for length in available if length <= max_len]

    if requested_max is None:
        raise ValueError("--max-seq-len is required when sampling without --eval-data-dir.")
    return list(range(1, requested_max + 1))


def _build_sample_source(
    *,
    task_name: Optional[str],
    task_kwargs: Mapping[str, Any],
    total_batch_size: int,
    sub_batch_size: int,
    range_eval_seed: int,
):
    if not task_name:
        raise ValueError("--task is required when sampling without --eval-data-dir.")
    task = core.make_task(task_name, task_kwargs)
    batches_for_length = core.make_range_evaluation_batch_source(
        task,
        total_batch_size=total_batch_size,
        sub_batch_size=sub_batch_size,
        seed=range_eval_seed,
    )

    return task_name, dict(task_kwargs), batches_for_length


def _build_file_source(eval_data_dir: str):
    metadata = core.load_eval_metadata(eval_data_dir)
    eval_data = core.load_eval_data(eval_data_dir)

    task_name = metadata.get("task_name")
    task_kwargs = metadata.get("task_kwargs", {})

    def batches_for_length(length: int, rng_key: jax.Array):
        del rng_key
        batches = eval_data.get(length)
        if not batches:
            raise ValueError(f"No pre-generated evaluation batches for length {length}.")
        return batches

    return metadata, eval_data, task_name, task_kwargs, batches_for_length


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate LDRU predictions under selected binary tree shapes."
    )
    parser.add_argument("--model-path", required=True, help="Pickle file containing Haiku params.")
    parser.add_argument(
        "--activation",
        required=True,
        choices=("relu", "silu"),
        help="Activation used by the trained LDRU preprocessing/feed-forward path.",
    )
    parser.add_argument(
        "--operator",
        default="auto",
        choices=("auto", *core.OPERATOR_CLASSES),
        help="Binary operator override; auto detects from checkpoint params.",
    )
    parser.add_argument("--eval-data-dir", default=None)
    parser.add_argument("--task", choices=sorted(constants.TASK_BUILDERS), default=None)
    parser.add_argument("--task-kwargs", default=None, help="JSON object, e.g. '{\"n\": 4}'.")
    parser.add_argument("--max-seq-len", type=_positive_int, default=500)
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=None,
        help="Deprecated alias for --total-batch-size in sampled mode.",
    )
    parser.add_argument(
        "--total-batch-size",
        type=_positive_int,
        default=512,
        help="Total examples per length for range-evaluation sampled mode.",
    )
    parser.add_argument(
        "--sub-batch-size",
        type=_positive_int,
        default=64,
        help="Sub-batch size for range-evaluation sampled mode.",
    )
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
        help="Group sampled lengths by their padded power-of-two length before evaluation.",
    )
    parser.add_argument(
        "--max-bucket-examples",
        type=_positive_int,
        default=1024,
        help="Maximum padded examples per bucketed evaluation call.",
    )
    parser.add_argument("--seed", type=int, default=1, help="Random-tree seed.")
    parser.add_argument(
        "--range-eval-seed",
        type=int,
        default=1,
        help="Seed for sampled batches; default matches range_evaluation_sample.",
    )
    parser.add_argument("--output", default=None, help="Output JSON path. Prints JSON if omitted.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tree_modes = core.parse_tree_modes(args.tree_modes)
    params = core.load_hk_params(args.model_path)
    evaluator = core.build_evaluator(
        params,
        activation_name=args.activation,
        operator=args.operator,
    )
    total_batch_size = args.batch_size or args.total_batch_size

    data_source = "range_evaluation_sample"
    metadata = None
    eval_data = None
    if args.eval_data_dir:
        if args.bucket_by_padded_length:
            raise ValueError("--bucket-by-padded-length is only supported in sampled mode.")
        data_source = "eval_data"
        metadata, eval_data, task_name, task_kwargs, batches_for_length = _build_file_source(
            args.eval_data_dir
        )
    else:
        task_kwargs = _parse_task_kwargs(args.task_kwargs)
        task_name, task_kwargs, batches_for_length = _build_sample_source(
            task_name=args.task,
            task_kwargs=task_kwargs,
            total_batch_size=total_batch_size,
            sub_batch_size=args.sub_batch_size,
            range_eval_seed=args.range_eval_seed,
        )

    lengths = _resolve_lengths(
        requested_max=args.max_seq_len,
        eval_data=eval_data,
        metadata=metadata,
    )
    if not lengths:
        raise ValueError("No sequence lengths selected for evaluation.")

    evaluate_fn = (
        core.evaluate_lengths_bucketed
        if args.bucket_by_padded_length
        else core.evaluate_lengths
    )
    eval_kwargs = {
        "evaluator": evaluator,
        "lengths": lengths,
        "batches_for_length": batches_for_length,
        "seed": args.seed,
        "num_random_trees": args.num_random_trees,
        "tree_modes": tree_modes,
    }
    if args.bucket_by_padded_length:
        eval_kwargs["max_bucket_examples"] = args.max_bucket_examples
    by_length = evaluate_fn(**eval_kwargs)

    result = {
        "config": {
            "model_path": args.model_path,
            "activation": args.activation,
            "operator": args.operator,
            "detected_architecture": evaluator.info.architecture,
            "detected_operator": evaluator.info.operator,
            "data_source": data_source,
            "eval_data_dir": args.eval_data_dir,
            "task": task_name,
            "task_kwargs": task_kwargs,
            "max_seq_len": max(lengths),
            "batch_size": total_batch_size,
            "total_batch_size": total_batch_size,
            "sub_batch_size": args.sub_batch_size,
            "num_random_trees": args.num_random_trees,
            "tree_modes": list(tree_modes),
            "bucket_by_padded_length": args.bucket_by_padded_length,
            "max_bucket_examples": args.max_bucket_examples,
            "seed": args.seed,
            "range_eval_seed": args.range_eval_seed,
        },
        "model": {
            "architecture": evaluator.info.architecture,
            "operator": evaluator.info.operator,
            "input_dim": evaluator.info.input_dim,
            "embedding_dim": evaluator.info.embedding_dim,
            "output_dim": evaluator.info.output_dim,
            "activation": evaluator.info.activation,
            "exact_tree_lengths": evaluator.info.exact_tree_lengths,
        },
        "eval_metadata": metadata,
        "by_length": by_length,
    }

    output = core.json_dumps_stable(result)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
