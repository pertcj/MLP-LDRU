"""Recognize aa* bb* cc* dd* ee* with uniform proposals and swap negatives."""

import functools
from typing import Mapping

import jax
from jax import nn as jnn
from jax import numpy as jnp
from jax import random as jrandom

from mlp_ldru.tasks import task


def _is_positive(sequences: jnp.ndarray) -> jnp.ndarray:
  """Check that every symbol occurs and the sequence is nondecreasing."""
  ordered = jnp.all(sequences[:, 1:] >= sequences[:, :-1], axis=1)
  all_symbols = jnp.all(
      jnp.any(sequences[:, :, None] == jnp.arange(5), axis=1), axis=1
  )
  return ordered & all_symbols


def _swap_unequal_interior(rng: jnp.ndarray,
                           positives: jnp.ndarray) -> jnp.ndarray:
  """Turn positive strings into negatives, preserving counts and endpoints."""
  batch_size, length = positives.shape
  first_rng, second_rng = jrandom.split(rng)
  rows = jnp.arange(batch_size)
  positions = jnp.arange(length)[None, :]

  first = jrandom.randint(first_rng, (batch_size,), 1, length - 1)
  first_symbols = positives[rows, first]
  eligible = (
      (positions > 0)
      & (positions < length - 1)
      & (positives != first_symbols[:, None])
  )
  # A positive always has interior b, c, and d, so eligible is nonempty.
  second = jrandom.categorical(
      second_rng, jnp.where(eligible, 0.0, -jnp.inf), axis=1
  )
  second_symbols = positives[rows, second]
  negatives = positives.at[rows, first].set(second_symbols)
  return negatives.at[rows, second].set(first_symbols)


class AA_BB_CC_DD_EE(task.GeneralizationTask):
  """Alphabet: a=0, b=1, c=2, d=3, e=4. Reject=0, accept=1.

  At length >= 5, positives are uniform over the accepted strings.
  Each batch draws p uniformly from [0, 1); each negative independently
  uses a uniform proposal with probability p, otherwise a swap of its
  positive counterpart. Accepted uniform proposals are repaired by a swap.
  Swaps preserve symbol counts and both endpoints.
  Even batches are balanced; odd batches have one extra positive.
  At length < 5, all strings are sampled uniformly and rejected.
  """

  @functools.partial(jax.jit, static_argnums=(0, 2, 3))
  def sample_batch(self, rng: jnp.ndarray, batch_size: int,
                   length: int) -> Mapping[str, jnp.ndarray]:
    """Return one-hot inputs (B, n, 5) and one-hot labels (B, 2)."""
    if length < 0 or batch_size < 1:
      raise ValueError("length must be nonnegative and batch_size positive")

    shuffle_rng, rng = jrandom.split(rng)
    if length < 5:
      sequences = jrandom.randint(rng, (batch_size, length), 0, 5)
      labels = jnp.zeros((batch_size,), dtype=jnp.int32)
    else:
      pair_count = (batch_size + 1) // 2
      cut_rng, uniform_rng, swap_rng, repair_rng, mix_rng, source_rng = (
          jrandom.split(rng, 6)
      )

      # Four distinct cut points give five nonempty blocks, uniformly.
      cut_points = jrandom.permutation(
          cut_rng,
          jnp.broadcast_to(jnp.arange(1, length), (pair_count, length - 1)),
          axis=1,
          independent=True,
      )[:, :4]
      cut_points = jnp.sort(cut_points, axis=1)
      positives = jnp.sum(
          jnp.arange(length)[None, :, None] >= cut_points[:, None, :],
          axis=-1,
      ).astype(jnp.int32)

      swap_negatives = _swap_unequal_interior(swap_rng, positives)
      uniform_proposals = jrandom.randint(
          uniform_rng, (pair_count, length), 0, 5
      )
      needs_repair = _is_positive(uniform_proposals)
      # Give the swap helper only valid positives; unused rows are fillers.
      repair_inputs = jnp.where(needs_repair[:, None], uniform_proposals,
                                positives)
      repaired = _swap_unequal_interior(repair_rng, repair_inputs)
      uniform_negatives = jnp.where(
          needs_repair[:, None], repaired, uniform_proposals
      )

      uniform_probability = jrandom.uniform(mix_rng)
      use_uniform = jrandom.bernoulli(
          source_rng, uniform_probability, (pair_count,)
      )
      negatives = jnp.where(
          use_uniform[:, None], uniform_negatives, swap_negatives
      )
      sequences = jnp.concatenate((positives, negatives), axis=0)[:batch_size]
      labels = jnp.concatenate((
          jnp.ones((pair_count,), dtype=jnp.int32),
          jnp.zeros((pair_count,), dtype=jnp.int32),
      ))[:batch_size]

    order = jrandom.permutation(shuffle_rng, batch_size)
    return {
        'input': jnn.one_hot(sequences[order], num_classes=self.input_size),
        'output': jnn.one_hot(labels[order], num_classes=self.output_size),
    }

  @property
  def input_size(self) -> int:
    return 5

  @property
  def output_size(self) -> int:
    return 2
