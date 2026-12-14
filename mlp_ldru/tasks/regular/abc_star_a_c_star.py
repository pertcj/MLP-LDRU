"""Recognize (a|b|c)* a (c)* using paired positive/negative examples."""

import functools
from typing import Mapping

import jax
from jax import nn as jnn
from jax import numpy as jnp
from jax import random as jrandom

from mlp_ldru.tasks import task


class ABC_star_A_C_star(task.GeneralizationTask):
  """(A|B|C)* A C*
  Alphabet: a=0, b=1, c=2. Labels: reject=0, accept=1."""

  @functools.partial(jax.jit, static_argnums=(0, 2, 3))
  def sample_batch(self, rng: jnp.ndarray, batch_size: int,
                   length: int) -> Mapping[str, jnp.ndarray]:
    """Returns a batch of strings and the expected class."""
    # 1. Sample trailing Cs length as k between 0 and n - 2.
    # 2. Sample a prefix p, length between 0 and n - k - 1, this must contain at least one B.
    # 3. Construct positive with pAC^k
    # 4. Take half the batch to twist to negatives 
    #  - Swap any B in p with A (always able to do)
    # Return balanced batch of positive and negative examples.
    half_batch = batch_size // 2
    shuffle_rng, rng = jrandom.split(rng)
    labels = (
        jnp.arange(batch_size) >= half_batch
    ).astype(jnp.int32)

    if length == 1:
        # Negatives are B or C; positives are A.
        sequences = jrandom.randint(
            rng, shape=(batch_size, 1),
            minval=1, maxval=3,
        )
        sequences = jnp.where(labels[:, None] == 1, 0, sequences)
    else:
        k_rng, sample_rng, b_pos_rng = jrandom.split(rng, 3)
        rows = jnp.arange(batch_size)

        ks = jrandom.randint(
            k_rng, shape=(batch_size,),
            minval=0, maxval=length - 1,
        )
        p_lens = length - ks - 1

        sequences = jrandom.randint(
            sample_rng, shape=(batch_size, length),
            minval=0, maxval=3,
        )
        b_pos = jrandom.randint(
            b_pos_rng, shape=(batch_size,),
            minval=0, maxval=p_lens,
        )

        sequences = sequences.at[rows, p_lens].set(0)
        sequences = sequences.at[rows, b_pos].set(1)

        suffix_mask = (
            jnp.arange(length)[None, :] >= (length - ks)[:, None]
        )
        sequences = jnp.where(suffix_mask, 2, sequences)

        half_batch = batch_size // 2
        neg_rows = rows[:half_batch]

        sequences = sequences.at[
            neg_rows, b_pos[:half_batch]
        ].set(0)
        sequences = sequences.at[
            neg_rows, p_lens[:half_batch]
        ].set(1)

        # 0 = rejected, 1 = accepted.
        labels = (rows >= half_batch).astype(jnp.int32)

    # Shuffle the batch
    shuffled_indices = jrandom.permutation(shuffle_rng, jnp.arange(batch_size))
    sequences = sequences[shuffled_indices]
    labels = labels[shuffled_indices]

    one_hot_strings = jnn.one_hot(sequences, num_classes=3)
    one_hot_labels = jnn.one_hot(labels, num_classes=self.output_size)

    return {
        'input': one_hot_strings,
        'output': one_hot_labels,
    }

  @property
  def input_size(self) -> int:
    """Returns the input size for the models."""
    return 3

  @property
  def output_size(self) -> int:
    """Returns the output size for the models."""
    return 2
