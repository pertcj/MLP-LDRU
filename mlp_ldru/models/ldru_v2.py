from typing import Any, Optional, Callable

import chex
import haiku as hk
import jax
import jax.numpy as jnp
import jax.nn as jnn
import jax.random as jrandom
import numpy as np
import logging

@chex.dataclass
class LDRUConfig:
  """Hyperparameters used in the Transformer architectures."""
  # The size of the model output (i.e., the output vocabulary size).
  output_size: int
  # The dimension of the first embedding.
  embedding_dim: int
  # The number of heads per layer.
  num_layers: Optional[int] = 1
  # The probability that each element is discarded by the dropout modules.
  dropout_prob: float = 0.0
  # The parameter initialization scale for the embeddings.
  emb_init_scale: float = 0.02
  # Whether to use the embeddings rather than raw inputs.
  use_embeddings: bool = True
  # How much larger the hidden layer of the feedforward network should be
  # compared to the `embedding_dim`.
  widening_factor: int = 4

  # The type of operator to use in the LDRU
  operator: Optional[Callable] = None

  # Vocabulary size (for embedding layer)
  vocab_size: Optional[int] = None 

  activation: Callable = jnn.relu

class BinaryOperator(hk.Module):
    """Haiku implementation of BinaryOperator that takes (..., 2, E) without concat/split."""
    def __init__(self, embedding_size: int, activation: Callable = jnn.relu, dropout_rate: float = 0.0):
        super().__init__(name="BinaryOperator")
        self.activation = activation
        self.dropout_rate = dropout_rate

    def __call__(self, xy: jnp.ndarray) -> jnp.ndarray:
        """
        Args:
            xy: Tensor of shape (..., 2, E).
        Returns:
            Tensor of shape (..., E).
        """
        hidden_dim = xy.shape[-1]  # E
        x, y = xy[..., 0, :], xy[..., 1, :]
        init = hk.initializers.VarianceScaling(1.0, "fan_avg", "truncated_normal")

        # Flatten pair dim for the MLP: (..., 2E)
        pair = jnp.reshape(xy, xy.shape[:-2] + (2 * hidden_dim,))

        mix_0 = hk.Linear(2 * hidden_dim, w_init=init)(pair)
        mix_0 = self.activation(mix_0)
        mix_1 = hk.Linear(4 * hidden_dim, w_init=init)(mix_0)
        mix_1 = self.activation(mix_1)
        weights = hk.Linear(2 * hidden_dim, w_init=init)(mix_1) + mix_0
        weights = jnp.reshape(weights, weights.shape[:-1] + (2, hidden_dim))

        scaled = weights * xy

        x_prime = hk.Linear(hidden_dim, w_init=hk.initializers.Identity())(scaled[..., 0, :])
        y_prime = hk.Linear(hidden_dim, w_init=hk.initializers.Identity())(scaled[..., 1, :])

        out =  hk.Linear(hidden_dim, w_init=hk.initializers.Identity())(x_prime + y_prime)
        is_pad_y = jnp.isclose(jnp.sum(jnp.abs(y), axis=-1, keepdims=True), 0.0)
        is_pad_x = jnp.isclose(jnp.sum(jnp.abs(x), axis=-1, keepdims=True), 0.0)
        both_pad = is_pad_x & is_pad_y

         # pass through x when y is pad, and y when x is pad, otherwise use the output of the operator
        out = jnp.where(is_pad_y, x, jnp.where(is_pad_x, y, out))
        out = jnp.where(both_pad, jnp.zeros_like(out), out)  # if both are pad, output should be pad (zero)
        return out

class GRCOperator(hk.Module):
    """
    Haiku version of GRC
    Gated Residual Cell (GRC) operator as described in "Ordered Memory"
    (https://proceedings.neurips.cc/paper_files/paper/2019/file/d8e1344e27a5b08cdfd5d027d9b8d6de-Paper.pdf).
    """
    def __init__(self, embedding_size: int, activation: Callable = jnn.relu, dropout_rate: float = 0.0):
        super().__init__(name="GRCOperator")
        self.embedding_size = embedding_size
        self.dropout_rate = dropout_rate
        self.activation = hk.LayerNorm(axis=-1, create_scale=True, create_offset=True)

    def __call__(self, xy: jnp.ndarray) -> jnp.ndarray:
        """
        Args:
            xy: Tensor of shape (..., 2, E), where E == embedding_size.
                 xy[..., 0, :] plays the role of vi, xy[..., 1, :] of hi.
                
        Returns:
            Tensor of shape (..., E).
        """
        hidden_size = self.embedding_size
        init = hk.initializers.VarianceScaling(1.0, "fan_avg", "truncated_normal")

        # vi, hi: (..., E)
        vi = xy[..., 0, :]
        hi = xy[..., 1, :]

        # Flatten pair dim: (..., 2E)  — equivalent to concat([vi, hi], -1)
        pair = jnp.reshape(xy, xy.shape[:-2] + (2 * hidden_size,))

        # MLP: 2H -> 4H -> 4H  (no dropout here; add hk.dropout if needed)
        h = hk.dropout(hk.next_rng_key(), self.dropout_rate, pair)
        h = hk.Linear(4 * hidden_size, w_init=init)(h)
        h = jnn.relu(h)
        h = hk.dropout(hk.next_rng_key(), self.dropout_rate, h)
        h = hk.Linear(4 * hidden_size, w_init=init)(h)

        # Reshape to (..., 4, H) and slice instead of split
        h = jnp.reshape(h, h.shape[:-1] + (4, hidden_size))
        gates_raw = h[..., :3, :]      # (..., 3, H)  -> vg, hg, cg
        cell = h[..., 3, :]            # (..., H)

        gates = jnn.sigmoid(gates_raw)  # (..., 3, H)
        vg = gates[..., 0, :]          # (..., H)
        hg = gates[..., 1, :]          # (..., H)
        cg = gates[..., 2, :]          # (..., H)

        # output = activation(vg * vi + hg * hi + cg * cell)
        out = self.activation(vg * vi + hg * hi + cg * cell)
        return out

class ElementwiseSum(hk.Module):
   """Elementwise combination of two inputs."""
   def __init__(self, embedding_size: int, activation: Callable = jax.nn.relu, dropout_rate: float = 0.0):
       super().__init__(name="ElementwiseSum")

   def __call__(self, xy: jnp.ndarray) -> jnp.ndarray:
       return xy[..., 0, :] + xy[..., 1, :]
   
class LinearCat(hk.Module):
   """Linear projection of concatenation of two inputs."""
   def __init__(self, embedding_size: int, activation: Callable = jax.nn.relu, dropout_rate: float = 0.0):
       super().__init__(name="LinearCat")

   def __call__(self, xy: jnp.ndarray) -> jnp.ndarray:
        """Concatenate x and y, then apply a linear transformation."""
        concat = jnp.concatenate([xy[..., 0, :], xy[..., 1, :]], axis=-1)
        return hk.Linear(xy.shape[-1], w_init=hk.initializers.VarianceScaling(1.0, "fan_avg", "truncated_normal"))(concat)
   
class GatedSum(hk.Module):
    """Gated sum of two inputs."""
    def __init__(self, embedding_size: int, activation: Callable = jax.nn.sigmoid, dropout_rate: float = 0.0):
        super().__init__(name="GatedSum")
        # self.activation = activation

    def __call__(self, xy: jnp.ndarray) -> jnp.ndarray:
        concat = jnp.concatenate([xy[..., 0, :], xy[..., 1, :]], axis=-1)
        gate = hk.Linear(xy.shape[-1], w_init=hk.initializers.VarianceScaling(1.0, "fan_avg", "truncated_normal"))(concat)
        gate = jax.nn.sigmoid(gate)
        return gate * xy[..., 0, :] + (1 - gate) * xy[..., 1, :]

class LDRU(hk.Module):
    def __init__(self, config):
        super().__init__(name=None)
        self._config = config
        # self.inner_norm = hk.LayerNorm(axis=-1, create_scale=True, create_offset=True, name="inner_norm")
        self.inner_norm = hk.LayerNorm(axis=-1, create_scale=True, create_offset=True, name="inner_norm")
        self.binary_operator = config.operator(self._config.embedding_dim, dropout_rate=self._config.dropout_prob)

        init = hk.initializers.VarianceScaling(config.emb_init_scale, "fan_avg", "truncated_normal")
        self.fc_0 = hk.Linear(self._config.embedding_dim * self._config.widening_factor, w_init=init)
        self.fc_1 = hk.Linear(self._config.embedding_dim, w_init=init)
        self.fc = hk.Sequential([self.fc_0, self._config.activation, self.fc_1])

    def __call__(self, h, mask: chex.Array=None) -> chex.Array:
      
        B, L, E = h.shape
        if mask is None:
            mask = jnp.ones((B, L, 1)) # no masking

        max_adaptive_layers = int(np.ceil(np.log2(L)))
        max_size = 2 ** max_adaptive_layers
        if L < max_size:
            # Pad to the next power of 2
            pad_width = ((0, 0), (0, max_size - L), (0, 0))  # only pad length dimension
            h = jnp.pad(h, pad_width, mode="constant", constant_values=0)
            mask = jnp.pad(mask, ((0, 0), (0, max_size - L), (0, 0)), mode="constant", constant_values=0)
            # jax.debug.print("Padded from {} to {}", L, max_size)
            L = max_size
  
        mask = mask.astype(jnp.bool_)
        # dropout_rng = hk.next_rng_key()
        def adaptive_scan(h, i_mask):
            
            def body_fun(i, carry):
                h, inner_mask, updates_list, updates_mask = carry

                # per-example schedule
                mask_lengths = jnp.sum(inner_mask, axis=(1, 2))
                do_step = (mask_lengths > 1)[:, None, None]           # (B,1,1) bool

                # Pair and pair-mask
                pairs  = h.reshape(B, L // 2, 2, E)                    # (B,L/2,2,E)
                # prev_h = pairs[:, :, 0, :]               # (B,L/2,E)
                pm     = inner_mask.reshape(B, L // 2, 2, 1)           # (B,L/2,2,1)
                pair_any = pm.max(axis=2).astype(jnp.bool_)            # (B,L/2,1)

                # Mask inputs BEFORE the op
                pairs_hm = pairs * pm                                  # (B,L/2,2,E)

                # Proposed update
                updates = self.binary_operator(pairs_hm)               # (B,L/2,E)
                updates = updates * pair_any                           # (B,L/2,E)

                prop = self.fc(updates) + updates
                prop = self.inner_norm(prop)

                # prop = hk.dropout(dropout_rng, self._config.dropout_prob, prop)
                prop = hk.dropout(hk.next_rng_key(), self._config.dropout_prob, prop)

                prop = prop * pair_any

                # Advance proposal: keep left half, zero right
                h_prop    = jnp.concatenate([prop, jnp.zeros_like(prop)], axis=1)      # (B,L,E)
                mask_prop = jnp.concatenate([pair_any, jnp.zeros_like(pair_any)], axis=1)  # (B,L,1)

                # Freeze BOTH when not stepping
                h_next    = jnp.where(do_step, h_prop,  h)
                mask_next = jnp.where(do_step, mask_prop, inner_mask)

                # Final zeroing; keep mask binary
                mask_next = (mask_next > 0).astype(jnp.bool_)
                h_next    = h_next * mask_next

                updates_list = updates_list.at[:, :, :, i+1].set(h_next)
                updates_mask = updates_mask.at[:, :, :, i+1].set(mask_next)

                return (h_next, mask_next, updates_list, updates_mask)

            # Initialize storage for combined embeddings and their masks
            # Shape: (B, L, E, max_adaptive_layers)
            updates_list = jnp.zeros((B, L, E, max_adaptive_layers+1), dtype=h.dtype)
            updates_list = updates_list.at[:, :, :, 0].set(h)  # initial input is "update 0"
            updates_mask = jnp.zeros((B, L, 1, max_adaptive_layers+1), dtype=jnp.bool_)
            updates_mask = updates_mask.at[:, :, :, 0].set(i_mask)  # initial input mask

            final_h, final_mask, all_updates, all_masks = hk.fori_loop(
                0, max_adaptive_layers, body_fun, (h, i_mask, updates_list, updates_mask)
            )
            
            return final_h, final_mask, all_updates, all_masks
        
        if L > 1:
          h, mask_n, all_updates, all_masks = adaptive_scan(h, mask)
        else:
            all_updates = h[..., None]
            all_masks = mask[..., None]                          

        return h, all_updates, all_masks
        

class LDRUEncoder(hk.Module):
  """Transformer Encoder (Vaswani et al., 2017)."""

  def __init__(
      self,
      config: LDRUConfig,
      name: Optional[str] = None,
  ) -> None:
    """Initializes the transformer encoder.

    Args:
      config: The hyperparameters used in Transformer architectures.
      name: The name of the module.
    """
    super().__init__(name=name)
    self._config = config
    self.init_norm = hk.LayerNorm(axis=-1, create_scale=True, create_offset=True, name="init_norm")
    self.act = self._config.activation

  def __call__(self, x: jnp.ndarray, pad_id=None) -> chex.Array:
    embs_init = hk.initializers.VarianceScaling(self._config.emb_init_scale, "fan_avg", "truncated_normal")
    if x.ndim == 2:
        # x: (B, T) int32
        embeddings = hk.Embed(
            vocab_size=self._config.vocab_size,
            embed_dim=self._config.embedding_dim,
            w_init=embs_init,
        )(x)
    elif x.ndim == 3:
        # x: (B, T, E) one-hot encoded
        if self._config.use_embeddings:
            # Since `x` is one-hot encoded, using hk.Linear is equivalent to
            # hk.Embed with hk.EmbedLookupStyle.ONE_HOT.
            # embs_init = hk.initializers.TruncatedNormal(
            #     stddev=self._config.emb_init_scale)
            # self._config.emb_init_scale
            embeddings = hk.Linear(self._config.embedding_dim, with_bias=False, w_init=embs_init)(x)

        else:
            embeddings = x

    B, L, E = embeddings.shape
    if pad_id is not None:
        if x.ndim == 2:
            # ids path
            causal_mask = (x != pad_id)            # (B, L) bool
        elif x.ndim == 3:
            # one-hot path
            causal_mask = (x[..., pad_id] != 1)    # (B, L) bool
        else:
            raise ValueError(f"unexpected x.ndim={x.ndim}")
    else:
        causal_mask = jnp.ones((B, L), dtype=jnp.bool_)

    causal_mask = causal_mask[:, :, None]  # (B, L, 1)

    embeddings = embeddings * causal_mask  # (B,L,1) broadcast


    h = embeddings
    # Brought out of a single LDRU for access
    h = self.init_norm(h)
    res = h.copy()
    h = hk.Linear(self._config.embedding_dim * self._config.widening_factor)(h)
    h = self.act(h)
    h = hk.Linear(self._config.embedding_dim)(h) + res
    h = hk.dropout(hk.next_rng_key(), self._config.dropout_prob, h) * causal_mask

    layers = [LDRU(self._config) for _ in range(self._config.num_layers)]

    for _, layer in enumerate(layers):
        h, all_updates, all_masks = layer(h, causal_mask)                  # [B, L, E]

    return h, all_updates, all_masks

def make_ldru(
    output_size: int,
    embedding_dim: int,
    return_all_outputs: bool = False,
    num_layers: Optional[int] = 1,
    binary_operator: hk.Module = BinaryOperator,
    return_embeddings: bool = False,
    **kwargs,
) -> Callable[[chex.Array], chex.Array]:
  """Returns a LDRU encoder model."""
  config = LDRUConfig(
      output_size=output_size,
      embedding_dim=embedding_dim,
      dropout_prob=kwargs["dropout_prob"] if "dropout_prob" in kwargs else 0.0,
      num_layers=num_layers,
      operator=binary_operator,
      vocab_size=kwargs["vocab_size"] if "vocab_size" in kwargs else None,
      activation=kwargs["activation"] if "activation" in kwargs else jnn.relu,
  )
  logging.info(config)

  def ldru(inputs: chex.Array, pad_id=None) -> chex.Array:
    outputs, all_updates, all_masks = LDRUEncoder(config)(inputs, pad_id=pad_id)

    if not return_all_outputs:
      outputs = outputs[:, 0, :]

    prediction = hk.Linear(output_size, name="classifier")(outputs)

    if return_embeddings:
      return prediction, all_updates, all_masks
    return prediction

  return ldru

if __name__ == "__main__":
    # Parameters for a toy run
    B, L, E = 1, 10, 12  # batch size, sequence length, input vocab size
    output_size = 5     # e.g. logits over 4 classes
    embedding_dim = 8

    # Fake one-hot input: shape [B, L, E]
    rng = np.random.default_rng(0)
    indices = rng.integers(low=1, high=E, size=(B, L))
    x_np = np.eye(E, dtype=np.float32)[indices]  # [B, L, E]
    x = jnp.asarray(x_np)

    # Build model
    def forward_fn(x):
        return make_ldru(
            output_size=output_size,
            embedding_dim=embedding_dim,
            num_layers=1,
            dropout_prob=0.0,
        )(x)

    forward = hk.transform(forward_fn)

    # Initialize
    rng_key = jax.random.PRNGKey(42)
    params = forward.init(rng_key, x)

    # Apply
    outputs = forward.apply(params, rng_key, x)
    print("Input shape :", x.shape)
    print("Output shape:", outputs.shape)
    print("Output sample:\n", outputs)
