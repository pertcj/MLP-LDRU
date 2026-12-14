"""Opt-in range evaluation with fused metrics and fewer host synchronizations.

Existing training jobs keep using range_evaluation.py. For new callers, use::

    from mlp_ldru.training import range_evaluation_fast
    results = range_evaluation_fast.range_evaluation_sample(
        eval_params, cache_dir="/path/to/private/jax-cache")

The EvaluationParams and result format match the original evaluator. Sequence
lengths and RNG draws are preserved; there is no implicit padding. Each new
input shape still needs compilation on the first sweep. The optional persistent
cache reuses compiled programs across subsequent runs with compatible models,
JAX versions, and hardware, including runs with different parameter values.
"""

import logging
import os
import random
from time import perf_counter
from typing import Any, Callable, List, Mapping, Optional

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import tqdm
from jax.experimental.compilation_cache import compilation_cache

from mlp_ldru.training.range_evaluation import (
    EvaluationParams,
    load_evaluation_data,
    load_metadata,
)


def _evaluation_step(eval_params: EvaluationParams) -> Callable:
    """Keep params dynamic so cached executables also work for other seeds."""
    model = eval_params.model
    accuracy_fn = eval_params.accuracy_fn
    is_autoregressive = getattr(eval_params, "is_autoregressive", False)

    @jax.jit
    def evaluate(params, rng, batch):
        if is_autoregressive:
            outputs = model.apply(
                params, rng, batch['input'],
                jnp.empty_like(batch['output']), sample=True)
        else:
            outputs = model.apply(params, rng, batch['input'])
        return jnp.mean(accuracy_fn(outputs, batch['output']))

    return evaluate


def _range_evaluation(
    eval_params: EvaluationParams,
    use_tqdm: bool,
    writer: Optional[Any],
    *,
    sample: bool,
    cache_dir: Optional[str],
    max_cached_lengths: Optional[int],
) -> List[Mapping[str, Any]]:
    if max_cached_lengths is not None and max_cached_lengths < 1:
        raise ValueError("max_cached_lengths must be positive or None")
    if sample:
        if eval_params.sub_batch_size < 1 or eval_params.total_batch_size < 1:
            raise ValueError("Batch sizes must be positive")
        if eval_params.total_batch_size % eval_params.sub_batch_size:
            raise ValueError("total_batch_size must be divisible by sub_batch_size")

    if cache_dir is not None:
        # This is an explicit, process-wide JAX setting. No cache directory is
        # configured unless the caller supplies one. Use a private directory.
        # JAX 0.4.x may have initialized its disk cache as disabled during
        # training. Reset that handle so setting a directory here takes effect.
        # This neither deletes disk entries nor clears in-memory JIT caches.
        compilation_cache.reset_cache()
        compilation_cache.set_cache_dir(os.fspath(cache_dir))
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

    start = perf_counter()
    random.seed(1)
    np.random.seed(1)
    rng_seq = hk.PRNGSequence(1)
    evaluate = _evaluation_step(eval_params)
    eval_data = None if sample else load_evaluation_data(eval_params.data_file_path)
    lengths = range(1, eval_params.max_test_length + 1)
    if use_tqdm:
        lengths = tqdm.tqdm(lengths, desc="Evaluating")

    results = []
    try:
        for length in lengths:
            if sample:
                # Keep interleaved sampling/model keys identical to the original.
                batches = (
                    eval_params.sample_batch(
                        next(rng_seq), eval_params.sub_batch_size, length)
                    for _ in range(
                        eval_params.total_batch_size // eval_params.sub_batch_size)
                )
            else:
                batches = eval_data.get(length, [])

            # Queue scalar results without converting each batch to a Python
            # float. device_get waits once, after all sub-batches are submitted.
            scores = [
                evaluate(eval_params.params, next(rng_seq), batch)
                for batch in batches
            ]
            if scores:
                accuracy = float(np.mean(np.asarray(jax.device_get(scores), dtype=float)))
            else:
                logging.warning("No evaluation batches for length %s", length)
                accuracy = float('nan')

            log_data = {'length': length, 'accuracy': accuracy}
            results.append(log_data)
            logging.info(log_data)
            if writer is not None:
                # One aggregate per length, rather than eight events at the
                # same step or recomputing the metric to write it again.
                writer.add_scalar("range_eval/accuracy", accuracy, length)

            if max_cached_lengths is not None and length % max_cached_lengths == 0:
                # Bound this evaluator's executables without invalidating all
                # JAX caches (including the sampler and training functions).
                evaluate.clear_cache()
    finally:
        evaluate.clear_cache()

    logging.info("Time taken for evaluation: %.3fs", perf_counter() - start)
    return results


def range_evaluation_sample(
    eval_params: EvaluationParams,
    use_tqdm: bool = False,
    writer: Optional[Any] = None,
    *,
    cache_dir: Optional[str] = None,
    max_cached_lengths: Optional[int] = 32,
) -> List[Mapping[str, Any]]:
    """Evaluate sampled batches with exactly the original sampling RNG stream.

    cache_dir opts into JAX's process-wide disk compilation cache. Setting
    max_cached_lengths=None retains this evaluator's executables for the sweep.
    Samplers retain their own compilation caches independently.
    """
    return _range_evaluation(
        eval_params, use_tqdm, writer, sample=True, cache_dir=cache_dir,
        max_cached_lengths=max_cached_lengths)


def range_evaluation_file(
    eval_params: EvaluationParams,
    use_tqdm: bool = False,
    writer: Optional[Any] = None,
    *,
    cache_dir: Optional[str] = None,
    max_cached_lengths: Optional[int] = 32,
) -> List[Mapping[str, Any]]:
    """Evaluate legacy evaluation_data.pkl[.gz] batches with fused metrics."""
    return _range_evaluation(
        eval_params, use_tqdm, writer, sample=False, cache_dir=cache_dir,
        max_cached_lengths=max_cached_lengths)
