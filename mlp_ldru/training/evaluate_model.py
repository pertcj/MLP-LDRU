"""Evaluate example.py Haiku checkpoints on padded NPZ datasets using CPU."""

import argparse
from collections.abc import Mapping
import json
import logging
import os
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np


def _boolean(value):
    if value.lower() not in ("true", "false"):
        raise argparse.ArgumentTypeError("Expected True or False")
    return value.lower() == "true"


def create_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Haiku parameter pickle saved by example.py.")
    parser.add_argument("--eval_data_path", required=True, help="NPZ file or task directory containing NPZ files.")
    parser.add_argument("--task", required=True)
    parser.add_argument("--architecture", default="ldru")
    parser.add_argument("--seed", default=1, type=int, help="Evaluation RNG seed.")
    parser.add_argument("--mod", default=5, type=int)
    parser.add_argument("--n", default=2, type=int)
    parser.add_argument("--num_symbols", default=2, type=int)
    parser.add_argument("--sequence_length", default=40, type=int)
    parser.add_argument("--embedding_dim", default=64, type=int)
    parser.add_argument("--num_heads", default=4, type=int)
    parser.add_argument("--num_t_matrices", default=8, type=int)
    parser.add_argument("--num_layers", default=1, type=int)
    parser.add_argument("--chunk_size", default=None, type=int,
                        help="Defaults to 2 for RegularGPT, otherwise 0 (no chunking).")
    parser.add_argument("--thickness", default=1, type=int)
    parser.add_argument("--share_weight", nargs="?", const=True, default=False, type=_boolean)
    parser.add_argument("--operator", default="MLP")
    parser.add_argument("--positional_encodings", default="none")
    parser.add_argument("--rt_eval_tree_mode", default="balanced", choices=("balanced", "random", "mixed"))
    parser.add_argument("--rt_random_tree_prob", default=0.5, type=float)
    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--min_test_length", default=1, type=int)
    parser.add_argument("--max_range_test_length", default=None, type=int)
    parser.add_argument("--cache_dir", default=None, help="Optional persistent CPU compilation cache directory.")
    parser.add_argument("--output", default=None, help="Defaults to <checkpoint>.eval.json.")
    return parser


def task_kwargs(args):
    if args.task == "modular_arithmetic":
        return {"modulus": args.mod}
    if args.task == "d_n":
        return {"n": args.n, "training_length": args.sequence_length}
    if args.task == "n_prefix_symbols":
        return {"num_symbols": args.num_symbols, "prefix_length": args.n}
    return {}


def build_model(args):
    """Reconstruct the task and dropout-free model using example.py defaults."""
    import haiku as hk

    from mlp_ldru.models import positional_encodings
    from mlp_ldru.training import constants

    if args.task not in constants.TASK_BUILDERS:
        raise ValueError(f"Unknown task {args.task!r}; choose from {sorted(constants.TASK_BUILDERS)}")
    if args.architecture not in constants.MODEL_BUILDERS:
        if args.architecture == "s5":
            raise ValueError("S5 is unavailable; install its optional dependency as described in README.md")
        raise ValueError(f"Unknown architecture {args.architecture!r}; choose from {sorted(constants.MODEL_BUILDERS)}")
    if args.operator not in constants.BINARY_OPERATORS:
        raise ValueError(f"Unknown operator {args.operator!r}; choose from {sorted(constants.BINARY_OPERATORS)}")
    is_regulargpt = args.architecture == "transformer_encoder" and args.num_layers == 0
    if args.chunk_size is None:
        args.chunk_size = 2 if is_regulargpt else 0
    if is_regulargpt and args.chunk_size != 2:
        raise ValueError("RegularGPT (--num_layers 0) requires --chunk_size 2")
    if args.positional_encodings.lower() == "none":
        position_encoding = None
        position_params = None
    else:
        if args.architecture != "transformer_encoder":
            raise ValueError("Positional encodings require --architecture transformer_encoder")
        position_encoding = positional_encodings.POS_ENC_TABLE.get(args.positional_encodings.upper())
        position_params = positional_encodings.POS_ENC_PARAMS_TABLE.get(args.positional_encodings.upper())
        if position_encoding is None:
            raise ValueError(f"Unknown positional encoding: {args.positional_encodings}")

    task = constants.TASK_BUILDERS[args.task](**task_kwargs(args))
    builder = constants.MODEL_BUILDERS[args.architecture]
    if args.architecture in ("rnn", "lstm"):
        model = builder(output_size=task.output_size, hidden_size=args.embedding_dim)
    elif args.architecture == "sdssm":
        model = builder(output_size=task.output_size, state_size=args.embedding_dim,
                        num_transition_matrices=args.num_t_matrices)
    else:
        model_kwargs = {
            "embedding_dim": args.embedding_dim,
            "dropout_prob": 0.0,
            "positional_encodings": position_encoding,
            "positional_encodings_params": position_params,
            "num_heads": args.num_heads,
            "share_weight": args.share_weight,
            "use_front_rear_pos": False,
            "num_layers": None if args.num_layers == 0 else args.num_layers,
            "emb_init_scale": 0.02,
            "chunk_size": None if args.chunk_size == 0 else args.chunk_size,
            "thickness": args.thickness,
        }
        if args.architecture in ("ldru", "rt_ldru"):
            model_kwargs["binary_operator"] = constants.BINARY_OPERATORS[args.operator]
        if args.architecture == "rt_ldru":
            if args.operator != "MLP":
                raise ValueError("rt_ldru v1 supports only --operator MLP")
            if not 0.0 <= args.rt_random_tree_prob <= 1.0:
                raise ValueError("--rt_random_tree_prob must be between 0 and 1")
            model_kwargs["tree_mode"] = args.rt_eval_tree_mode
            model_kwargs["random_tree_prob"] = args.rt_random_tree_prob
        model = builder(output_size=task.output_size, **model_kwargs)
    return task, hk.transform(model)


def load_checkpoint(path):
    """Load a raw Haiku parameter mapping onto CPU without initialization."""
    import haiku as hk
    import jax

    with open(path, "rb") as handle:
        params = pickle.load(handle)
    if (not isinstance(params, Mapping) or not params
            or any(not isinstance(module, Mapping) for module in params.values())
            or any(not np.issubdtype(np.asarray(value).dtype, np.number)
                   for module in params.values() for value in module.values())):
        raise ValueError(f"{path}: expected a raw Haiku parameter mapping saved by example.py")
    return jax.device_put(hk.data_structures.to_immutable_dict(params), jax.devices("cpu")[0])


def _dataset_files(eval_root):
    root = Path(eval_root)
    if root.is_dir():
        paths = sorted(path for path in root.glob("*.npz") if path.is_file())
    elif root.is_file() and root.suffix == ".npz":
        paths = [root]
    else:
        raise ValueError(f"Expected an NPZ file or task directory: {root}")
    if not paths:
        raise ValueError(f"No NPZ files found in {root}; select a task directory")
    return paths


def _validate_metadata(path, task_name, expected_kwargs):
    metadata_path = path.parent / "meta.json"
    if not metadata_path.is_file():
        return
    with metadata_path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, Mapping):
        raise ValueError(f"{metadata_path}: expected a metadata object")
    if "task_name" in metadata and metadata["task_name"] != task_name:
        raise ValueError(f"{metadata_path}: task mismatch: dataset uses {metadata['task_name']!r}, requested {task_name!r}")
    recorded_kwargs = metadata.get("task_kwargs", {})
    if not isinstance(recorded_kwargs, Mapping):
        raise ValueError(f"{metadata_path}: task_kwargs must be an object")
    for name, value in recorded_kwargs.items():
        if name not in expected_kwargs or expected_kwargs[name] != value:
            raise ValueError(f"{metadata_path}: task argument mismatch for {name}: dataset uses {value!r}, requested {expected_kwargs.get(name)!r}")


def _load_npz(path, task):
    try:
        with np.load(path, allow_pickle=False) as data:
            missing = {"input", "output", "lengths"}.difference(data.files)
            if missing:
                raise ValueError(f"missing arrays: {', '.join(sorted(missing))}")
            inputs, labels, lengths = data["input"], data["output"], data["lengths"]
        if inputs.ndim != 2 or labels.ndim != 1 or lengths.ndim != 1:
            raise ValueError("expected input [N, T], output [N], and lengths [N]")
        if inputs.shape[0] != labels.size or labels.size != lengths.size:
            raise ValueError("input, output, and lengths must have the same sample count")
        if any(not np.issubdtype(array.dtype, np.integer) for array in (inputs, labels, lengths)):
            raise ValueError("input, output, and lengths must contain integer values")
        if np.any((lengths < 1) | (lengths > inputs.shape[1])):
            raise ValueError("lengths must be between 1 and the input width")
        if np.any((labels < 0) | (labels >= task.output_size)):
            raise ValueError(f"output labels must be in [0, {task.output_size})")
        positions = np.arange(inputs.shape[1])
        for start in range(0, labels.size, 4096):
            batch_inputs = inputs[start:start + 4096]
            valid = positions[None, :] < lengths[start:start + 4096, None]
            tokens = batch_inputs[valid]
            if np.any((tokens < 0) | (tokens >= task.input_size)):
                raise ValueError(f"input token IDs must be in [0, {task.input_size}) before padding")
            if np.any(batch_inputs[~valid] != -1):
                raise ValueError("input padding after each recorded length must be -1")
    except (OSError, ValueError) as error:
        raise ValueError(f"Invalid NPZ dataset {path}: {error}") from error
    return inputs, labels, lengths


def _evaluation_step(model, task):
    import jax
    import jax.numpy as jnp

    @jax.jit
    def evaluate(params, rng, token_ids, labels):
        inputs = jax.nn.one_hot(token_ids, task.input_size, dtype=jnp.float32)
        targets = jax.nn.one_hot(labels, task.output_size, dtype=jnp.float32)
        logits = model.apply(params, rng, inputs)
        if logits.shape != (token_ids.shape[0], task.output_size):
            raise ValueError(f"Expected classifier logits [B, {task.output_size}], got {logits.shape}")
        correct = jnp.sum(jnp.argmax(logits, axis=-1) == labels)
        loss_sum = jnp.sum(task.pointwise_loss_fn(logits, targets))
        return correct, loss_sum

    return evaluate


def _metrics(count, correct, loss_sum):
    return {"count": count, "correct": correct,
            "accuracy": correct / count, "loss": loss_sum / count}


def evaluate_length_ranges(
    model, params, task, eval_root, *, task_name, expected_task_kwargs=None,
    batch_size=64, seed=1, min_test_length=1, max_test_length=None, cache_dir=None,
):
    """Return sample-weighted per-length and overall accuracy/loss on CPU.

    Each NPZ must contain input [N, T], output [N], and lengths [N] integer
    arrays. Inputs are right-padded with -1. Only one file is decompressed at
    a time, and only individual batches are converted to one-hot inputs.
    cache_dir opts into JAX's process-wide persistent compilation cache.
    """
    import haiku as hk
    import jax

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if min_test_length < 1 or (max_test_length is not None and max_test_length < min_test_length):
        raise ValueError("Require 1 <= min_test_length <= max_test_length")
    paths = _dataset_files(eval_root)
    if cache_dir is not None:
        from jax.experimental.compilation_cache import compilation_cache

        compilation_cache.reset_cache()
        compilation_cache.set_cache_dir(os.fspath(cache_dir))
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

    start_time = perf_counter()
    cpu = jax.devices("cpu")[0]
    totals = {}
    cached_lengths = set()
    evaluate = _evaluation_step(model, task)
    try:
        with jax.default_device(cpu):
            params = jax.device_put(params, cpu)
            rng = hk.PRNGSequence(seed)
            for path in paths:
                _validate_metadata(path, task_name, expected_task_kwargs or {})
                logging.info("Loading %s", path)
                inputs, labels, lengths = _load_npz(path, task)
                selected = np.flatnonzero(lengths >= min_test_length)
                if max_test_length is not None:
                    selected = selected[lengths[selected] <= max_test_length]
                ordered = selected[np.argsort(lengths[selected], kind="stable")]
                unique_lengths, starts, counts = np.unique(
                    lengths[ordered], return_index=True, return_counts=True)
                for length, offset, count in zip(unique_lengths, starts, counts):
                    length = int(length)
                    if length not in cached_lengths:
                        if len(cached_lengths) == 32:
                            evaluate.clear_cache()
                            cached_lengths.clear()
                        cached_lengths.add(length)
                    indices = ordered[offset:offset + count]
                    total = totals.setdefault(length, {"count": 0, "correct": 0, "loss_sum": 0.0})
                    for batch_start in range(0, len(indices), batch_size):
                        batch_indices = indices[batch_start:batch_start + batch_size]
                        token_ids = jax.device_put(inputs[batch_indices, :length].astype(np.int32), cpu)
                        targets = jax.device_put(labels[batch_indices].astype(np.int32), cpu)
                        try:
                            correct, loss_sum = jax.device_get(evaluate(params, next(rng), token_ids, targets))
                        except (ValueError, KeyError, TypeError) as error:
                            raise ValueError(
                                f"Model application failed for {path} at length {length}; "
                                f"check that checkpoint, architecture, and task flags match: {error}"
                            ) from error
                        if not np.isfinite(loss_sum):
                            raise ValueError(f"Non-finite model loss for {path} at length {length}")
                        total["count"] += len(batch_indices)
                        total["correct"] += int(correct)
                        total["loss_sum"] += float(loss_sum)
                    logging.info("Length %d: %s", length, _metrics(**total))
                del inputs, labels, lengths
    finally:
        evaluate.clear_cache()

    if not totals:
        raise ValueError("No examples remain in the selected length range")
    evaluation = [{"length": length, **_metrics(**total)} for length, total in sorted(totals.items())]
    overall = _metrics(
        sum(total["count"] for total in totals.values()),
        sum(total["correct"] for total in totals.values()),
        sum(total["loss_sum"] for total in totals.values()),
    )
    logging.info("Overall: %s (%.3fs)", overall, perf_counter() - start_time)
    return {"evaluation": evaluation, "overall": overall}


def main(argv=None):
    parser = create_parser()
    args = parser.parse_args(argv)
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["JAX_PLATFORM_NAME"] = "cpu"
    logging.basicConfig(format="%(asctime)s %(levelname)-8s %(message)s", level=logging.INFO)

    import jax

    args.output = args.output or f"{args.checkpoint}.eval.json"
    try:
        with jax.default_device(jax.devices("cpu")[0]):
            task, model = build_model(args)
            params = load_checkpoint(args.checkpoint)
            logging.info("Evaluating %s on CPU", args.checkpoint)
            results = evaluate_length_ranges(
                model, params, task, args.eval_data_path, task_name=args.task,
                expected_task_kwargs=task_kwargs(args), batch_size=args.batch_size,
                seed=args.seed, min_test_length=args.min_test_length,
                max_test_length=args.max_range_test_length, cache_dir=args.cache_dir,
            )
        results["config"] = {**vars(args), "device": "cpu", "dropout_prob": 0.0}
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2, allow_nan=False)
            handle.write("\n")
    except (OSError, ValueError, KeyError, TypeError, pickle.UnpicklingError, EOFError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")
    logging.info("Saved evaluation to %s", args.output)


if __name__ == "__main__":
    main()
