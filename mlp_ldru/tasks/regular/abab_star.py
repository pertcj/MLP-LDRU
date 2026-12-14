"""Recognize (abab)* using alternating strings and corrupted copies."""

import functools
from typing import Mapping

import jax
from jax import nn as jnn
from jax import numpy as jnp
from jax import random as jrandom

from mlp_ldru.tasks import task


class ABAB_star(task.GeneralizationTask):
  """Alphabet: a=0, b=1. Labels: reject=0, accept=1.

  At positive lengths divisible by four, half the batch (rounded down)
  is corrupted and the rest is accepted. At other positive lengths,
  each string is corrupted with probability 1/2; all are rejected.
  Corruption flips k distinct, uniformly selected positions, where k is
  uniform on {1, ..., length}. The empty string is accepted.
  """

  @functools.partial(jax.jit, static_argnums=(0, 2, 3))
  def sample_batch(self, rng: jnp.ndarray, batch_size: int,
                   length: int) -> Mapping[str, jnp.ndarray]:
    """Return one-hot inputs (B, n, 2) and one-hot labels (B, 2)."""
    if length < 0 or batch_size < 1:
      raise ValueError("length must be nonnegative and batch_size positive")

    if length == 0:
      sequences = jnp.zeros((batch_size, 0), dtype=jnp.int32)
      labels = jnp.ones((batch_size,), dtype=jnp.int32)
    else:
      shuffle_rng, choice_rng, count_rng, position_rng = jrandom.split(rng, 4)
      rows = jnp.arange(batch_size)
      pattern = (jnp.arange(length) % 2).astype(jnp.int32)

      if length % 4 == 0:
        corrupt = rows < batch_size // 2
        labels = (~corrupt).astype(jnp.int32)
      else:
        corrupt = jrandom.bernoulli(choice_rng, 0.5, (batch_size,))
        labels = jnp.zeros((batch_size,), dtype=jnp.int32)

      flip_counts = jrandom.randint(count_rng, (batch_size,), 1, length + 1)
      # Independent random ranks give a uniform subset of exactly k positions.
      ranks = jrandom.permutation(
          position_rng,
          jnp.broadcast_to(jnp.arange(length), (batch_size, length)),
          axis=1,
          independent=True,
      )
      flip_mask = (ranks < flip_counts[:, None]) & corrupt[:, None]
      sequences = pattern[None, :] ^ flip_mask.astype(jnp.int32)

      order = jrandom.permutation(shuffle_rng, batch_size)
      sequences = sequences[order]
      labels = labels[order]

    return {
        'input': jnn.one_hot(sequences, num_classes=self.input_size),
        'output': jnn.one_hot(labels, num_classes=self.output_size),
    }

  @property
  def input_size(self) -> int:
    return 2

  @property
  def output_size(self) -> int:
    return 2
