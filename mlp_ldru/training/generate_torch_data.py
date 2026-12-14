#!/usr/bin/env python3
"""
Script to pre-generate and save training (stream) and evaluation data for use in PyTorch experiments.

Training:
    - PyTorch-style stream datasets with padded index tensors
    - Sharded to keep memory bounded
    - Stored as data.npz (+ meta.json) per shard

Evaluation:
    - Range evaluation over lengths min_length..max_length (inclusive)
    - Padded index tensors in a single data.npz (+ meta.json)
"""

import os
import pickle
import json
import gzip
from typing import Callable, Dict, Any, List, Optional

import numpy as np
import jax.numpy as jnp
import haiku as hk
import tqdm
import argparse
from pathlib import Path

from mlp_ldru.training import constants

TASK_BUILDERS = constants.TASK_BUILDERS

# Type aliases
_Batch = Dict[str, jnp.ndarray]

# Keys that are assumed to be one-hot by default
default_one_hot_keys = {"input", "inputs", "x", "output", "outputs", "y", "labels", "targets"}


def _convert_batch_to_indices(
    batch_np: Dict[str, np.ndarray],
    one_hot_axis_map: Optional[Dict[str, int]] = None,
) -> Dict[str, np.ndarray]:
    """
    For selected keys, convert one-hot along some axis to integer indices
    with int32 dtype. Others are passed through unchanged.
    """
    converted: Dict[str, np.ndarray] = {}

    for key, arr in batch_np.items():
        axis = None

        if one_hot_axis_map is not None and key in one_hot_axis_map:
            axis = one_hot_axis_map[key]
        elif key in default_one_hot_keys:
            axis = arr.ndim - 1  # assume last axis is one-hot

        if axis is not None and arr.ndim > 1:
            idx = arr.argmax(axis=axis)
            converted[key] = idx.astype(np.int32)
        else:
            converted[key] = arr

    return converted


def generate_pytorch_stream_dataset(
    task_name: str,
    max_seq_length: int,
    batch_size: int,
    num_steps: int,
    output_dir: str,
    task_kwargs: Optional[Dict[str, Any]] = None,
    curriculum: Any = None,
    seed: int = 1,
    compress: bool = True,
    verbose: bool = True,
    shard_steps: Optional[int] = None,
    one_hot_axis_map: Optional[Dict[str, int]] = None,
) -> None:
    """
    Generate a padded dataset that simulates 'on-the-fly' synthetic training
    batches over a fixed number of steps, with variable sequence lengths
    sampled from a curriculum.

    Data is sharded and stored on disk as:

        # if compress=True:
        <output_dir>/
          pytorch_stream_padded_maxL{L}_bs{B}_steps{S}_shard0000/
            data.npz          # keys: all batch keys + 'lengths', 'steps'
            meta.json

        # if compress=False:
        <output_dir>/
          pytorch_stream_padded_maxL{L}_bs{B}_steps{S}_shard0000/
            <key>.npy         # for each key
            lengths.npy
            steps.npy
            meta.json

    Tensors are converted to indices for keys in `default_one_hot_keys`
    (or according to one_hot_axis_map) before padding.

    one_hot_axis_map:
        Optional dict mapping key -> axis to argmax over for one-hot tensors.
        If None, defaults:
            - last axis for keys in default_one_hot_keys.
    """
    if task_name not in TASK_BUILDERS:
        raise ValueError(f"Unknown task: {task_name}. Available tasks: {list(TASK_BUILDERS.keys())}")

    # Initialise task
    task_kwargs = task_kwargs or {}
    task_builder = TASK_BUILDERS[task_name]
    if hasattr(task_builder, "func"):
        task = task_builder(**task_kwargs)
    else:
        task = task_builder(**task_kwargs)
    sample_batch_fn = task.sample_batch

    # Curriculum: default Uniform[1, max_seq_length]
    if curriculum is None:
        from mlp_ldru.training import curriculum as curriculum_lib
        curriculum = curriculum_lib.UniformCurriculum(
            values=list(range(1, max_seq_length + 1))
        )

    import random

    np.random.seed(seed)
    random.seed(seed)

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"Generating PyTorch padded stream dataset for task: {task_name}")
        print(f"max_seq_length={max_seq_length}, batch_size={batch_size}, num_steps={num_steps}")
        print(f"seed={seed}")
        print(f"Output directory: {output_dir}")
        print(f"Curriculum: {type(curriculum).__name__}")
        if shard_steps is not None:
            print(f"Sharding: {shard_steps} steps per shard")
        print(f"Compression: {'npz (per shard)' if compress else 'none'}")

    # ------------------------------------------------------------------
    # Probe shapes ONCE using a separate RNG so we don't disturb stream RNG
    # ------------------------------------------------------------------
    probe_rng = hk.PRNGSequence(seed + 123456)

    probe_length = None
    probe_batch = None
    for L in range(1, max_seq_length + 1):
        try:
            probe_candidate = sample_batch_fn(next(probe_rng), batch_size=batch_size, length=L)
            probe_length = L
            probe_batch = probe_candidate
            break
        except Exception:
            continue

    if probe_batch is None:
        raise RuntimeError(
            f"Could not obtain a valid probe batch for task '{task_name}' "
            f"for any length in [1, {max_seq_length}]."
        )

    probe_batch_np_raw = {k: np.array(v) for k, v in probe_batch.items()}
    probe_batch_np = _convert_batch_to_indices(probe_batch_np_raw, one_hot_axis_map=one_hot_axis_map)

    # Identify sequence axis per key:
    # 1) Prefer axis with size == probe_length
    # 2) Otherwise: longest axis >=1 with size <= max_seq_length
    seq_axis_per_key: Dict[str, int] = {}
    for key, arr in probe_batch_np.items():
        seq_axis = None

        for ax in range(1, arr.ndim):
            if arr.shape[ax] == probe_length:
                seq_axis = ax
                break

        if seq_axis is None:
            for ax in range(1, arr.ndim):
                if arr.shape[ax] <= max_seq_length:
                    if seq_axis is None or arr.shape[ax] > arr.shape[seq_axis]:
                        seq_axis = ax

        seq_axis_per_key[key] = seq_axis

    # RNG for the actual stream
    rng_seq = hk.PRNGSequence(seed)

    # Sharding
    if shard_steps is None or shard_steps >= num_steps:
        shard_steps = num_steps
    num_shards = (num_steps + shard_steps - 1) // shard_steps  # ceil

    # ------------------------------------------------------------------
    # Helper: generate one shard [step_start, step_end)
    # ------------------------------------------------------------------
    def generate_shard(shard_idx: int, step_start: int, step_end: int) -> None:
        steps_in_shard = step_end - step_start
        shard_samples = steps_in_shard * batch_size

        if verbose:
            print(f"\n[SHARD {shard_idx+1}/{num_shards}] "
                  f"steps {step_start}..{step_end-1} (count={steps_in_shard})")

        # Allocate arrays for this shard only
        flat_data: Dict[str, np.ndarray] = {}
        for key, arr in probe_batch_np.items():
            seq_axis = seq_axis_per_key[key]

            if np.issubdtype(arr.dtype, np.integer):
                pad_value = -1
            elif np.issubdtype(arr.dtype, np.floating):
                pad_value = 0.0
            elif np.issubdtype(arr.dtype, np.bool_):
                pad_value = False
            else:
                pad_value = 0

            if seq_axis is None:
                out_shape = (shard_samples,) + arr.shape[1:]
            else:
                out_shape = (
                    (shard_samples,)
                    + arr.shape[1:seq_axis]
                    + (max_seq_length,)
                    + arr.shape[seq_axis + 1 :]
                )

            flat_data[key] = np.full(out_shape, pad_value, dtype=arr.dtype)

        lengths_vec = np.zeros(shard_samples, dtype=np.int32)
        steps_vec = np.zeros(shard_samples, dtype=np.int32)

        def write_batch(local_step_idx: int, global_step_idx: int, batch_np_conv: Dict[str, np.ndarray]) -> None:
            base = local_step_idx * batch_size
            sample_slice = slice(base, base + batch_size)

            actual_lengths = []

            for key, arr in batch_np_conv.items():
                seq_axis = seq_axis_per_key[key]
                dst = flat_data[key][sample_slice]

                if seq_axis is None:
                    if dst.shape[1:] != arr.shape[1:]:
                        raise ValueError(
                            f"Non-sequence shape mismatch for key '{key}' at global step {global_step_idx}: "
                            f"dst.shape[1:]={dst.shape[1:]}, arr.shape[1:]={arr.shape[1:]}"
                        )
                    dst[...] = arr
                else:
                    actual_len = arr.shape[seq_axis]
                    target_len = min(actual_len, max_seq_length)
                    actual_lengths.append(target_len)

                    dst_slicer = [slice(None)] * dst.ndim
                    dst_slicer[seq_axis] = slice(0, target_len)

                    src_slicer = [slice(None)] * arr.ndim
                    src_slicer[seq_axis] = slice(0, target_len)

                    dst[tuple(dst_slicer)] = arr[tuple(src_slicer)]

            if not actual_lengths:
                effective_len = 0
            else:
                effective_len = max(actual_lengths)

            lengths_vec[sample_slice] = effective_len
            steps_vec[sample_slice] = global_step_idx

        shard_range = range(step_start, step_end)
        if verbose:
            shard_range = tqdm.tqdm(shard_range, desc=f"Shard {shard_idx+1}/{num_shards}")

        for local_idx, global_step in enumerate(shard_range):
            req_len = curriculum.sample_sequence_length(global_step)
            batch = sample_batch_fn(next(rng_seq), batch_size=batch_size, length=req_len)
            batch_np_raw = {k: np.array(v) for k, v in batch.items()}
            batch_np_conv = _convert_batch_to_indices(batch_np_raw, one_hot_axis_map=one_hot_axis_map)
            write_batch(local_idx, global_step, batch_np_conv)

        # ---------- Save shard ----------
        base_name = (
            f"pytorch_stream_padded_maxL{max_seq_length}_bs{batch_size}"
            f"_steps{num_steps}_shard{shard_idx:04d}"
        )
        shard_dir = os.path.join(output_dir, base_name)
        os.makedirs(shard_dir, exist_ok=True)

        if compress:
            # Single compressed npz for all arrays
            arrays_for_npz = {}
            for key, arr in flat_data.items():
                arrays_for_npz[key] = arr
            arrays_for_npz["lengths"] = lengths_vec
            arrays_for_npz["steps"] = steps_vec

            np.savez_compressed(os.path.join(shard_dir, "data.npz"), **arrays_for_npz)
        else:
            # Separate .npy files
            for key, arr in flat_data.items():
                np.save(os.path.join(shard_dir, f"{key}.npy"), arr)
            np.save(os.path.join(shard_dir, "lengths.npy"), lengths_vec)
            np.save(os.path.join(shard_dir, "steps.npy"), steps_vec)

        shard_metadata = {
            "task_name": task_name,
            "task_kwargs": task_kwargs,
            "max_seq_length": max_seq_length,
            "batch_size": batch_size,
            "num_steps_total": num_steps,
            "shard_index": shard_idx,
            "num_shards": num_shards,
            "step_start": step_start,
            "step_end": step_end,
            "shard_steps": steps_in_shard,
            "shard_samples": shard_samples,
            "seed": seed,
            "format": "pytorch_stream_padded_shard_npy_indices_npz" if compress
                      else "pytorch_stream_padded_shard_npy_indices",
            "curriculum_class": type(curriculum).__name__,
            "curriculum_repr": repr(curriculum),
            "seq_axis_per_key": seq_axis_per_key,
            "compressed": compress,
        }

        with open(os.path.join(shard_dir, "meta.json"), "w") as f_meta:
            json.dump(shard_metadata, f_meta)

        if verbose:
            total_bytes = 0
            for fname in os.listdir(shard_dir):
                path = os.path.join(shard_dir, fname)
                if os.path.isfile(path):
                    total_bytes += os.path.getsize(path)
            size_mb = total_bytes / (1024 * 1024)
            print(f"Shard {shard_idx+1}/{num_shards} total size: {size_mb:.2f} MB")

    # ------------------------------------------------------------------
    # Generate all shards
    # ------------------------------------------------------------------
    for shard_idx in range(num_shards):
        step_start = shard_idx * shard_steps
        step_end = min(num_steps, (shard_idx + 1) * shard_steps)
        generate_shard(shard_idx, step_start, step_end)

    if verbose:
        print("\nAll shards generated.")


def generate_evaluation_dataset(
    task_name: str,
    max_test_length: int,
    total_batch_size: int,
    sub_batch_size: int,
    output_dir: str,
    task_kwargs: Optional[Dict[str, Any]] = None,
    seed: int = 1,
    compress: bool = True,
    verbose: bool = True,
    one_hot_axis_map: Optional[Dict[str, int]] = None,
    min_test_length: int = 1,
) -> None:
    """
    Generate and save evaluation data as padded index tensors, aligned with
    the stream format but in a single file:

        output_dir/
          data.npz   # keys: all batch keys (indices) + 'lengths'
          meta.json

    Layout:
        - For each key K, we allocate a single array:
              [total_samples, ..., max_test_length, ...]
          where the sequence axis is detected via a probe batch.
        - total_samples = (max_test_length - min_test_length + 1) * total_batch_size
        - 'lengths'[i] stores the true (clamped) sequence length for sample i.

    Args:
        task_name: Name of the task from TASK_BUILDERS
        max_test_length: Maximum sequence length to generate (inclusive)
        total_batch_size: Total number of samples per length
        sub_batch_size: Size of sub-batches (for memory management)
        output_dir: Directory to save the generated data
        task_kwargs: Additional keyword arguments for task initialization
        seed: Random seed for reproducibility
        compress: If True, save data.npz with np.savez_compressed, else np.savez
        verbose: Whether to show progress bar
        one_hot_axis_map: Optional mapping key -> axis for one-hot conversion
        min_test_length: Minimum sequence length to generate (inclusive, default 1)
    """
    if not 1 <= min_test_length <= max_test_length:
        raise ValueError("Require 1 <= min_test_length <= max_test_length")

    if task_name not in TASK_BUILDERS:
        raise ValueError(f"Unknown task: {task_name}. Available tasks: {list(TASK_BUILDERS.keys())}")

    # Initialise task
    task_kwargs = task_kwargs or {}
    task_builder = TASK_BUILDERS[task_name]
    if hasattr(task_builder, "func"):
        task = task_builder(**task_kwargs)
    else:
        task = task_builder(**task_kwargs)
    sample_batch_fn = task.sample_batch

    # Seed
    np.random.seed(seed)
    rng_seq = hk.PRNGSequence(seed)

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"Generating EVAL data (indices) for task: {task_name}")
        print(f"  min_test_length   : {min_test_length}")
        print(f"  max_test_length   : {max_test_length}")
        print(f"  total_batch_size  : {total_batch_size} per length")
        print(f"  sub_batch_size    : {sub_batch_size}")
        print(f"  seed              : {seed}")
        print(f"  output_dir        : {output_dir}")
        print(f"  compression (npz) : {'compressed' if compress else 'uncompressed'}")

    if total_batch_size % sub_batch_size != 0:
        raise ValueError(
            f"total_batch_size ({total_batch_size}) must be divisible by sub_batch_size ({sub_batch_size})"
        )

    num_sub_batches = total_batch_size // sub_batch_size
    total_samples = (max_test_length - min_test_length + 1) * total_batch_size

    # ---------------------------------------------------------
    # Probe shapes once to infer seq_axis_per_key and padding
    # ---------------------------------------------------------
    probe_length = None
    probe_batch = None
    probe_rng = hk.PRNGSequence(seed + 123456)

    for L in range(min_test_length, max_test_length + 1):
        try:
            probe_candidate = sample_batch_fn(next(probe_rng), sub_batch_size, L)
            probe_length = L
            probe_batch = probe_candidate
            break
        except Exception:
            continue

    if probe_batch is None:
        raise RuntimeError(
            f"Could not obtain a valid probe batch for task '{task_name}' "
            f"for any length in [{min_test_length}, {max_test_length}]."
        )

    probe_batch_np_raw = {k: np.array(v) for k, v in probe_batch.items()}
    probe_batch_np = _convert_batch_to_indices(probe_batch_np_raw, one_hot_axis_map=one_hot_axis_map)

    # Identify sequence axis per key:
    # 1) Prefer axis with size == probe_length
    # 2) Otherwise: longest axis >=1 with size <= max_test_length
    seq_axis_per_key: Dict[str, int] = {}
    for key, arr in probe_batch_np.items():
        seq_axis = None

        for ax in range(1, arr.ndim):
            if arr.shape[ax] == probe_length:
                seq_axis = ax
                break

        if seq_axis is None:
            for ax in range(1, arr.ndim):
                if arr.shape[ax] <= max_test_length:
                    if seq_axis is None or arr.shape[ax] > arr.shape[seq_axis]:
                        seq_axis = ax

        seq_axis_per_key[key] = seq_axis

    # ---------------------------------------------------------
    # Allocate padded arrays
    # ---------------------------------------------------------
    flat_data: Dict[str, np.ndarray] = {}
    for key, arr in probe_batch_np.items():
        seq_axis = seq_axis_per_key[key]

        if np.issubdtype(arr.dtype, np.integer):
            pad_value = -1
        elif np.issubdtype(arr.dtype, np.floating):
            pad_value = 0.0
        elif np.issubdtype(arr.dtype, np.bool_):
            pad_value = False
        else:
            pad_value = 0

        if seq_axis is None:
            out_shape = (total_samples,) + arr.shape[1:]
        else:
            out_shape = (
                (total_samples,)
                + arr.shape[1:seq_axis]
                + (max_test_length,)
                + arr.shape[seq_axis + 1 :]
            )

        flat_data[key] = np.full(out_shape, pad_value, dtype=arr.dtype)

    lengths_vec = np.zeros(total_samples, dtype=np.int32)

    # ---------------------------------------------------------
    # Main generation loop: lengths min_test_length..max_test_length
    # ---------------------------------------------------------
    def write_batch(global_sample_offset: int, length_requested: int, batch_np_conv: Dict[str, np.ndarray]) -> int:
        """
        Write one sub-batch starting at global_sample_offset.
        Returns new offset = global_sample_offset + sub_batch_size.
        """
        sample_slice = slice(global_sample_offset, global_sample_offset + sub_batch_size)
        actual_lengths = []

        for key, arr in batch_np_conv.items():
            seq_axis = seq_axis_per_key[key]
            dst = flat_data[key][sample_slice]

            if seq_axis is None:
                if dst.shape[1:] != arr.shape[1:]:
                    raise ValueError(
                        f"Non-sequence shape mismatch for key '{key}': "
                        f"dst.shape[1:]={dst.shape[1:]}, arr.shape[1:]={arr.shape[1:]}"
                    )
                dst[...] = arr
            else:
                actual_len = arr.shape[seq_axis]
                target_len = min(actual_len, max_test_length)
                actual_lengths.append(target_len)

                dst_slicer = [slice(None)] * dst.ndim
                dst_slicer[seq_axis] = slice(0, target_len)

                src_slicer = [slice(None)] * arr.ndim
                src_slicer[seq_axis] = slice(0, target_len)

                dst[tuple(dst_slicer)] = arr[tuple(src_slicer)]

        effective_len = max(actual_lengths) if actual_lengths else min(length_requested, max_test_length)
        lengths_vec[sample_slice] = effective_len

        return global_sample_offset + sub_batch_size

    sample_offset = 0
    length_iter = range(min_test_length, max_test_length + 1)
    if verbose:
        length_iter = tqdm.tqdm(length_iter, desc="Generating eval lengths")

    for length in length_iter:
        for _ in range(num_sub_batches):
            batch = sample_batch_fn(next(rng_seq), sub_batch_size, length)
            batch_np_raw = {k: np.array(v) for k, v in batch.items()}
            batch_np_conv = _convert_batch_to_indices(batch_np_raw, one_hot_axis_map=one_hot_axis_map)
            sample_offset = write_batch(sample_offset, length, batch_np_conv)

    assert sample_offset == total_samples, "Internal error: sample_offset mismatch"

    # ---------------------------------------------------------
    # Save as data.npz (+ meta.json)
    # ---------------------------------------------------------
    arrays_for_npz = dict(flat_data)
    arrays_for_npz["lengths"] = lengths_vec

    data_path = os.path.join(output_dir, "data.npz")
    if compress:
        np.savez_compressed(data_path, **arrays_for_npz)
    else:
        np.savez(data_path, **arrays_for_npz)

    metadata = {
        "task_name": task_name,
        "task_kwargs": task_kwargs,
        "min_test_length": min_test_length,
        "max_test_length": max_test_length,
        "total_batch_size": total_batch_size,
        "sub_batch_size": sub_batch_size,
        "seed": seed,
        "num_sub_batches": num_sub_batches,
        "total_samples": total_samples,
        "format": "eval_padded_indices_npz" if compress else "eval_padded_indices_npy",
        "seq_axis_per_key": seq_axis_per_key,
        "compressed": compress,
    }

    meta_path = os.path.join(output_dir, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f)

    if verbose:
        total_bytes = os.path.getsize(data_path) + os.path.getsize(meta_path)
        data_size_mb = total_bytes / (1024 * 1024)
        print(f"\nEval data generation complete!")
        print(f"Total size (data+meta): {data_size_mb:.2f} MB")


def generate_evaluation_dataset_from_function(
    sample_batch_fn: Callable[[jnp.ndarray, int, int], _Batch],
    max_test_length: int,
    total_batch_size: int,
    sub_batch_size: int,
    output_dir: str,
    seed: int = 1,
    compress: bool = True,
    verbose: bool = True,
    one_hot_axis_map: Optional[Dict[str, int]] = None,
    min_test_length: int = 1,
) -> None:
    """
    Generate and save evaluation data for lengths min_test_length..max_test_length
    (inclusive, min_test_length defaults to 1) using a custom
    sample_batch_fn, in the same padded index format as generate_evaluation_dataset.
    """
    if not 1 <= min_test_length <= max_test_length:
        raise ValueError("Require 1 <= min_test_length <= max_test_length")

    np.random.seed(seed)
    rng_seq = hk.PRNGSequence(seed)

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"Generating EVAL data with custom function (indices)")
        print(f"  min_test_length   : {min_test_length}")
        print(f"  max_test_length   : {max_test_length}")
        print(f"  total_batch_size  : {total_batch_size}")
        print(f"  sub_batch_size    : {sub_batch_size}")
        print(f"  seed              : {seed}")
        print(f"  output_dir        : {output_dir}")
        print(f"  compression (npz) : {'compressed' if compress else 'uncompressed'}")

    if total_batch_size % sub_batch_size != 0:
        raise ValueError(
            f"total_batch_size ({total_batch_size}) must be divisible by sub_batch_size ({sub_batch_size})"
        )

    num_sub_batches = total_batch_size // sub_batch_size
    total_samples = (max_test_length - min_test_length + 1) * total_batch_size

    # Probe shapes
    probe_length = None
    probe_batch = None
    probe_rng = hk.PRNGSequence(seed + 123456)

    for L in range(min_test_length, max_test_length + 1):
        try:
            probe_candidate = sample_batch_fn(next(probe_rng), sub_batch_size, L)
            probe_length = L
            probe_batch = probe_candidate
            break
        except Exception:
            continue

    if probe_batch is None:
        raise RuntimeError(
            f"Could not obtain a valid probe batch for any length in "
            f"[{min_test_length}, {max_test_length}]."
        )

    probe_batch_np_raw = {k: np.array(v) for k, v in probe_batch.items()}
    probe_batch_np = _convert_batch_to_indices(probe_batch_np_raw, one_hot_axis_map=one_hot_axis_map)

    seq_axis_per_key: Dict[str, int] = {}
    for key, arr in probe_batch_np.items():
        seq_axis = None
        for ax in range(1, arr.ndim):
            if arr.shape[ax] == probe_length:
                seq_axis = ax
                break
        if seq_axis is None:
            for ax in range(1, arr.ndim):
                if arr.shape[ax] <= max_test_length:
                    if seq_axis is None or arr.shape[ax] > arr.shape[seq_axis]:
                        seq_axis = ax
        seq_axis_per_key[key] = seq_axis

    flat_data: Dict[str, np.ndarray] = {}
    for key, arr in probe_batch_np.items():
        seq_axis = seq_axis_per_key[key]

        if np.issubdtype(arr.dtype, np.integer):
            pad_value = -1
        elif np.issubdtype(arr.dtype, np.floating):
            pad_value = 0.0
        elif np.issubdtype(arr.dtype, np.bool_):
            pad_value = False
        else:
            pad_value = 0

        if seq_axis is None:
            out_shape = (total_samples,) + arr.shape[1:]
        else:
            out_shape = (
                (total_samples,)
                + arr.shape[1:seq_axis]
                + (max_test_length,)
                + arr.shape[seq_axis + 1 :]
            )

        flat_data[key] = np.full(out_shape, pad_value, dtype=arr.dtype)

    lengths_vec = np.zeros(total_samples, dtype=np.int32)

    def write_batch(global_sample_offset: int, length_requested: int, batch_np_conv: Dict[str, np.ndarray]) -> int:
        sample_slice = slice(global_sample_offset, global_sample_offset + sub_batch_size)
        actual_lengths = []

        for key, arr in batch_np_conv.items():
            seq_axis = seq_axis_per_key[key]
            dst = flat_data[key][sample_slice]

            if seq_axis is None:
                if dst.shape[1:] != arr.shape[1:]:
                    raise ValueError(
                        f"Non-sequence shape mismatch for key '{key}': "
                        f"dst.shape[1:]={dst.shape[1:]}, arr.shape[1:]={arr.shape[1:]}"
                    )
                dst[...] = arr
            else:
                actual_len = arr.shape[seq_axis]
                target_len = min(actual_len, max_test_length)
                actual_lengths.append(target_len)

                dst_slicer = [slice(None)] * dst.ndim
                dst_slicer[seq_axis] = slice(0, target_len)

                src_slicer = [slice(None)] * arr.ndim
                src_slicer[seq_axis] = slice(0, target_len)

                dst[tuple(dst_slicer)] = arr[tuple(src_slicer)]

        effective_len = max(actual_lengths) if actual_lengths else min(length_requested, max_test_length)
        lengths_vec[sample_slice] = effective_len

        return global_sample_offset + sub_batch_size

    sample_offset = 0
    length_iter = range(min_test_length, max_test_length + 1)
    if verbose:
        length_iter = tqdm.tqdm(length_iter, desc="Generating eval lengths")

    for length in length_iter:
        for _ in range(num_sub_batches):
            batch = sample_batch_fn(next(rng_seq), sub_batch_size, length)
            batch_np_raw = {k: np.array(v) for k, v in batch.items()}
            batch_np_conv = _convert_batch_to_indices(batch_np_raw, one_hot_axis_map=one_hot_axis_map)
            sample_offset = write_batch(sample_offset, length, batch_np_conv)

    assert sample_offset == total_samples

    arrays_for_npz = dict(flat_data)
    arrays_for_npz["lengths"] = lengths_vec

    data_path = os.path.join(output_dir, "data.npz")
    if compress:
        np.savez_compressed(data_path, **arrays_for_npz)
    else:
        np.savez(data_path, **arrays_for_npz)

    metadata = {
        "custom_function": True,
        "min_test_length": min_test_length,
        "max_test_length": max_test_length,
        "total_batch_size": total_batch_size,
        "sub_batch_size": sub_batch_size,
        "seed": seed,
        "num_sub_batches": num_sub_batches,
        "total_samples": total_samples,
        "format": "eval_padded_indices_npz" if compress else "eval_padded_indices_npy",
        "seq_axis_per_key": seq_axis_per_key,
        "compressed": compress,
    }

    meta_path = os.path.join(output_dir, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f)

    if verbose:
        total_bytes = os.path.getsize(data_path) + os.path.getsize(meta_path)
        data_size_mb = total_bytes / (1024 * 1024)
        print(f"\nEval data generation complete!")
        print(f"Total size (data+meta): {data_size_mb:.2f} MB")


def load_evaluation_data(
    data_dir: str,
    length: int = None,
    compress: bool = None,
) -> Dict[int, List[_Batch]]:
    """
    Load pre-generated evaluation data.

    Supports:
        - New format: data.npz + meta.json with padded indices.
        - Legacy format: evaluation_data.pkl[.gz] with dict[length][batches].

    Returns:
        {length: [batch_dicts]} where each batch_dict has JAX arrays.
    """
    data_npz_path = os.path.join(data_dir, "data.npz")
    meta_json_path = os.path.join(data_dir, "meta.json")

    # New format: npz + json
    if os.path.exists(data_npz_path) and os.path.exists(meta_json_path):
        with open(meta_json_path, "r") as f:
            meta = json.load(f)

        npz = np.load(data_npz_path)
        keys = [k for k in npz.files if k != "lengths"]
        lengths_vec = npz["lengths"]
        min_test_length = meta.get("min_test_length", 1)
        max_test_length = meta["max_test_length"]
        total_batch_size = meta["total_batch_size"]

        result: Dict[int, List[_Batch]] = {}
        total_samples = lengths_vec.shape[0]
        expected_samples = (max_test_length - min_test_length + 1) * total_batch_size
        if total_samples != expected_samples:
            raise ValueError(
                f"Unexpected total_samples={total_samples}, expected={expected_samples} "
                f"(min_test_length={min_test_length}, max_test_length={max_test_length}, "
                f"total_batch_size={total_batch_size})"
            )

        sub_batch_size = meta["sub_batch_size"]
        num_sub_batches = meta["num_sub_batches"]

        for L in range(min_test_length, max_test_length + 1):
            start = (L - min_test_length) * total_batch_size
            end = start + total_batch_size
            batch_samples_idx = np.arange(start, end)

            batches_for_length: List[_Batch] = []
            for b in range(num_sub_batches):
                bs = b * sub_batch_size
                be = (b + 1) * sub_batch_size
                idx_slice = batch_samples_idx[bs:be]

                batch_dict: Dict[str, jnp.ndarray] = {}
                for key in keys:
                    arr = npz[key]
                    batch_dict[key] = jnp.array(arr[idx_slice])
                batch_dict["lengths"] = jnp.array(lengths_vec[idx_slice])

                batches_for_length.append(batch_dict)

            result[L] = batches_for_length

        if length is not None:
            if length not in result:
                raise ValueError(
                    f"Length {length} not found in eval data. "
                    f"Available: {min_test_length}..{max_test_length}"
                )
            return {length: result[length]}
        return result

    # Legacy format: pickle
    if compress is None:
        gz_path = os.path.join(data_dir, "evaluation_data.pkl.gz")
        pkl_path = os.path.join(data_dir, "evaluation_data.pkl")

        if os.path.exists(gz_path):
            compress = True
            filepath = gz_path
        elif os.path.exists(pkl_path):
            compress = False
            filepath = pkl_path
        else:
            raise FileNotFoundError(f"No evaluation data file found in {data_dir}")
    else:
        filename = "evaluation_data.pkl"
        if compress:
            filename += ".gz"
        filepath = os.path.join(data_dir, filename)

    if compress:
        with gzip.open(filepath, "rb") as f:
            all_data = pickle.load(f)
    else:
        with open(filepath, "rb") as f:
            all_data = pickle.load(f)

    jax_data: Dict[int, List[_Batch]] = {}
    for data_length, batches in all_data.items():
        jax_batches = []
        for batch in batches:
            jax_batch = {key: jnp.array(value) for key, value in batch.items()}
            jax_batches.append(jax_batch)
        jax_data[data_length] = jax_batches

    if length is not None:
        if length not in jax_data:
            raise ValueError(f"Length {length} not found in data. Available lengths: {list(jax_data.keys())}")
        return {length: jax_data[length]}

    return jax_data


def load_evaluation_data_for_length(
    data_dir: str,
    length: int,
    compress: bool = None,
) -> List[_Batch]:
    """
    Load pre-generated evaluation data for a specific length only.
    """
    data = load_evaluation_data(data_dir, length, compress)
    return data[length]


def load_metadata(data_dir: str) -> Dict[str, Any]:
    """Load metadata about the saved dataset."""
    meta_json = os.path.join(data_dir, "meta.json")
    if os.path.exists(meta_json):
        with open(meta_json, "r") as f:
            return json.load(f)

    metadata_path = os.path.join(data_dir, "metadata.pkl")
    with open(metadata_path, "rb") as f:
        return pickle.load(f)


def validate_dataset(data_dir: str, verbose: bool = True) -> bool:
    """
    Validate that the evaluation dataset exists and is loadable.
    """
    try:
        metadata = load_metadata(data_dir)
        min_length = metadata.get("min_test_length", 1)
        max_length = metadata["max_test_length"]
        expected_batches = metadata["num_sub_batches"]

        if verbose:
            print(f"Validating dataset with lengths {min_length}..{max_length}")

        all_data = load_evaluation_data(data_dir)

        missing_lengths = []
        corrupt_lengths = []

        for length in range(min_length, max_length + 1):
            if length not in all_data:
                missing_lengths.append(length)
            else:
                batches = all_data[length]
                if len(batches) != expected_batches:
                    corrupt_lengths.append(
                        f"length {length}: expected {expected_batches} batches, got {len(batches)}"
                    )

        if missing_lengths:
            print(f"Missing lengths: {missing_lengths}")
            return False

        if corrupt_lengths:
            print(f"Corrupt data: {corrupt_lengths}")
            return False

        if verbose:
            print("Dataset validation successful!")
            print(f"Found data for {len(all_data)} lengths")
            print(f"Each length has {expected_batches} batches")

        return True

    except Exception as e:
        print(f"Validation failed: {str(e)}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Generate training streams or evaluation data")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=list(TASK_BUILDERS.keys()) if TASK_BUILDERS else [],
        help="Task name to generate data for",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to save generated data",
    )

    # Eval mode arguments
    parser.add_argument(
        "--max-length",
        type=int,
        default=500,
        help="Maximum sequence length for evaluation (inclusive)",
    )
    parser.add_argument(
        "--min-length",
        type=int,
        default=1,
        help="Minimum sequence length for evaluation (inclusive, default 1)",
    )
    parser.add_argument(
        "--total-batch-size",
        type=int,
        default=512,
        help="Total batch size per length (evaluation)",
    )
    parser.add_argument(
        "--sub-batch-size",
        type=int,
        default=64,
        help="Sub-batch size (evaluation)",
    )

    # Stream mode arguments
    parser.add_argument(
        "--stream-mode",
        action="store_true",
        help="Generate PyTorch-style stream dataset instead of range evaluation",
    )
    parser.add_argument(
        "--max-stream-length",
        type=int,
        default=None,
        help="Maximum sequence length for PyTorch stream mode",
    )
    parser.add_argument(
        "--stream-batch-size",
        type=int,
        default=64,
        help="Batch size for PyTorch stream mode",
    )
    parser.add_argument(
        "--stream-steps",
        type=int,
        default=1000,
        help="Number of steps (batches) for PyTorch stream mode",
    )
    parser.add_argument(
        "--stream-shard-steps",
        type=int,
        default=None,
        help="If set, split stream into shards of this many steps each",
    )

    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--no-compress",
        action="store_true",
        help="Disable compression (npz uncompressed / no gzip for legacy)",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate existing dataset instead of generating (eval mode only)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output",
    )

    # Task-specific arguments
    parser.add_argument(
        "--task-kwargs",
        type=str,
        default="{}",
        help='JSON string with additional task arguments (e.g., \'{"depth": 4}\')',
    )

    args = parser.parse_args()

    if not TASK_BUILDERS:
        print("Error: No task builders available. Please check your imports.")
        exit(1)

    try:
        task_kwargs = json.loads(args.task_kwargs)
    except json.JSONDecodeError as e:
        print(f"Error parsing task-kwargs: {e}")
        exit(1)

    if args.validate and not args.stream_mode:
        success = validate_dataset(args.output_dir, verbose=not args.quiet)
        exit(0 if success else 1)

    print(f"Available tasks: {list(TASK_BUILDERS.keys())}")
    print(f"Selected task: {args.task}")

    compress = not args.no_compress
    verbose = not args.quiet

    if args.stream_mode:
        if args.max_stream_length is None:
            raise ValueError("stream-mode requires --max-stream-length")
        generate_pytorch_stream_dataset(
            task_name=args.task,
            max_seq_length=args.max_stream_length,
            batch_size=args.stream_batch_size,
            num_steps=args.stream_steps,
            output_dir=args.output_dir,
            task_kwargs=task_kwargs,
            seed=args.seed,
            compress=compress,
            verbose=verbose,
            shard_steps=args.stream_shard_steps,
        )
    else:
        generate_evaluation_dataset(
            task_name=args.task,
            min_test_length=args.min_length,
            max_test_length=args.max_length,
            total_batch_size=args.total_batch_size,
            sub_batch_size=args.sub_batch_size,
            output_dir=args.output_dir,
            task_kwargs=task_kwargs,
            seed=args.seed,
            compress=compress,
            verbose=verbose,
        )


if __name__ == "__main__":
    main()
