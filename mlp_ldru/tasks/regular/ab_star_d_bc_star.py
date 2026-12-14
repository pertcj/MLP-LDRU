"""Recognize (a|b)* d (b|c)* using paired positive/negative examples."""

import functools
from typing import Mapping

import jax
from jax import nn as jnn
from jax import numpy as jnp
from jax import random as jrandom

from mlp_ldru.tasks import task


class AB_star_D_BC_star(task.GeneralizationTask):
  """Alphabet: a=0, b=1, c=2, d=3. Labels: reject=0, accept=1.

  For length >= 3, each negative swaps two symbols across d in its
  positive counterpart, introducing exactly one misplaced a or c.
  For length >= 5, both endpoints are also preserved within each pair.
  Even batches contain complete pairs; odd batches have one extra positive.
  """

  @functools.partial(jax.jit, static_argnums=(0, 2, 3))
  def sample_batch(self, rng: jnp.ndarray, batch_size: int,
                   length: int) -> Mapping[str, jnp.ndarray]:
    """Return one-hot inputs (B, n, 4) and one-hot labels (B, 2)."""
    if length < 1:
      raise ValueError("length must be at least 1")
    if batch_size < 1:
      raise ValueError("batch_size must be at least 1")

    pair_count = (batch_size + 1) // 2
    rows = jnp.arange(pair_count)
    positions = jnp.arange(length)[None, :]
    marker_rng, token_rng, left_rng, right_rng, kind_rng, shuffle_rng = (
        jrandom.split(rng, 6)
    )

    if length == 1:
      positives = jnp.full((pair_count, 1), 3, dtype=jnp.int32)
      negatives = jrandom.randint(token_rng, (pair_count, 1), 0, 3)

    elif length == 2:
      # Exactly one d in each string; the other symbol determines validity.
      marker = jrandom.randint(marker_rng, (pair_count,), 0, 2)
      choices = jrandom.randint(token_rng, (pair_count,), 0, 2)
      positive_symbol = choices + (marker == 0).astype(jnp.int32)
      negative_symbol = jnp.where(marker == 0, 0, 2)
      positives = jnp.where(
          positions == marker[:, None], 3, positive_symbol[:, None]
      )
      negatives = jnp.where(
          positions == marker[:, None], 3, negative_symbol[:, None]
      )

    else:
      # From length five, leave one untouched endpoint on either side.
      margin = 1 if length >= 5 else 0
      marker = jrandom.randint(
          marker_rng, (pair_count,), 1 + margin, length - 1 - margin
      )
      left = jrandom.randint(left_rng, (pair_count,), margin, marker)
      right = jrandom.randint(
          right_rng, (pair_count,), marker + 1, length - margin
      )

      # Random a/b before d, and random b/c after d.
      tokens = jrandom.randint(token_rng, (pair_count, length), 0, 2)
      positives = jnp.where(positions < marker[:, None], tokens, tokens + 1)
      positives = positives.at[rows, marker].set(3)

      # Type 0: swap a and b, putting a after d.
      # Type 1: swap b and c, putting c before d.
      kind = jrandom.randint(kind_rng, (pair_count,), 0, 2)
      positives = positives.at[rows, left].set(kind)
      positives = positives.at[rows, right].set(kind + 1)
      negatives = positives.at[rows, left].set(kind + 1)
      negatives = negatives.at[rows, right].set(kind)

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
    return 4

  @property
  def output_size(self) -> int:
    return 2
