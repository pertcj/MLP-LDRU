"""TreeSpec-backed LDRU model with explicit binary-tree reductions."""

from functools import partial
from typing import Callable, NamedTuple, Optional, Tuple

import chex
import haiku as hk
import jax
import jax.numpy as jnp
import jax.nn as jnn

from mlp_ldru.models.ldru_v2 import BinaryOperator


class TreeSpec(NamedTuple):
  children: jnp.ndarray
  depth: jnp.ndarray


@chex.dataclass
class RTLDRUConfig:
  output_size: int
  embedding_dim: int
  num_layers: Optional[int] = 1
  dropout_prob: float = 0.0
  emb_init_scale: float = 0.02
  use_embeddings: bool = True
  widening_factor: int = 4
  operator: Callable = BinaryOperator
  vocab_size: Optional[int] = None
  activation: Callable = jnn.relu
  tree_mode: str = "mixed"
  random_tree_prob: float = 0.5


def make_balanced_tree_spec(length: int) -> TreeSpec:
  """Builds a deterministic ordered near-balanced full binary tree."""
  if length < 1:
    raise ValueError("length must be >= 1")
  if length == 1:
    return TreeSpec(
        children=jnp.zeros((0, 2), dtype=jnp.int32),
        depth=jnp.zeros((0,), dtype=jnp.int32),
    )

  children = []
  depths = []

  def build(start: int, stop: int) -> Tuple[int, int]:
    span = stop - start
    if span == 1:
      return start, 0

    mid = start + (span + 1) // 2
    left_id, left_height = build(start, mid)
    right_id, right_height = build(mid, stop)
    depth = max(left_height, right_height)
    node_id = length + len(children)
    children.append([left_id, right_id])
    depths.append(depth)
    return node_id, depth + 1

  build(0, length)
  return TreeSpec(
      children=jnp.asarray(children, dtype=jnp.int32),
      depth=jnp.asarray(depths, dtype=jnp.int32),
  )


@partial(jax.jit, static_argnames=("length",))
def make_random_tree_spec(length: int, rng_key: jax.Array) -> TreeSpec:
  """Samples an ordered random full binary tree and emits postorder children."""
  if length < 2:
    raise ValueError("length must be >= 2")

  max_nodes = 2 * length - 1
  empty = jnp.int32(-1)
  left = jnp.full((max_nodes,), empty, dtype=jnp.int32)
  right = jnp.full((max_nodes,), empty, dtype=jnp.int32)
  parent = jnp.full((max_nodes,), empty, dtype=jnp.int32)
  root = jnp.int32(0)
  node_count = jnp.int32(1)

  def grow_step(_, state):
    key, left, right, parent, root, node_count = state
    key, pick_key, side_key = jax.random.split(key, 3)
    old_node = jax.random.randint(
        pick_key, shape=(), minval=0, maxval=node_count, dtype=jnp.int32)
    old_goes_left = jax.random.bernoulli(side_key, 0.5)

    new_parent = node_count
    new_leaf = node_count + 1
    old_parent = parent[old_node]

    left_child = jnp.where(old_goes_left, old_node, new_leaf)
    right_child = jnp.where(old_goes_left, new_leaf, old_node)
    left = left.at[new_parent].set(left_child)
    right = right.at[new_parent].set(right_child)

    parent = parent.at[new_parent].set(old_parent)
    parent = parent.at[old_node].set(new_parent)
    parent = parent.at[new_leaf].set(new_parent)

    def rewire_root(args):
      lft, rgt, rt = args
      return lft, rgt, new_parent

    def rewire_nonroot(args):
      lft, rgt, rt = args
      is_left_child = lft[old_parent] == old_node
      new_l = jnp.where(is_left_child, new_parent, lft[old_parent])
      new_r = jnp.where(is_left_child, rgt[old_parent], new_parent)
      lft = lft.at[old_parent].set(new_l)
      rgt = rgt.at[old_parent].set(new_r)
      return lft, rgt, rt

    left, right, root = jax.lax.cond(
        old_node == root, rewire_root, rewire_nonroot, (left, right, root))
    return key, left, right, parent, root, node_count + 2

  state = (rng_key, left, right, parent, root, node_count)
  _, left, right, parent, root, _ = jax.lax.fori_loop(
      0, length - 1, grow_step, state)
  del parent

  out_id = jnp.full((max_nodes,), empty, dtype=jnp.int32)
  out_height = jnp.zeros((max_nodes,), dtype=jnp.int32)
  children = jnp.zeros((length - 1, 2), dtype=jnp.int32)
  depths = jnp.zeros((length - 1,), dtype=jnp.int32)

  stack_cap = 4 * max_nodes
  stack_node = jnp.zeros((stack_cap,), dtype=jnp.int32)
  stack_tag = jnp.zeros((stack_cap,), dtype=jnp.int32)
  sp = jnp.int32(0)
  stack_node = stack_node.at[sp].set(root)
  stack_tag = stack_tag.at[sp].set(0)
  sp = sp + 1
  next_leaf = jnp.int32(0)
  merge_idx = jnp.int32(0)

  def cond_fn(state):
    return state[7] > 0

  def body_fn(state):
    (left, right, out_id, out_height, children, depths, stack_node, sp,
     stack_tag, next_leaf, merge_idx) = state
    sp = sp - 1
    node = stack_node[sp]
    tag = stack_tag[sp]
    is_leaf = left[node] < 0

    def enter_node(st):
      (left, right, out_id, out_height, children, depths, stack_node, sp,
       stack_tag, next_leaf, merge_idx) = st

      def leaf_case(st2):
        (left, right, out_id, out_height, children, depths, stack_node, sp,
         stack_tag, next_leaf, merge_idx) = st2
        out_id = out_id.at[node].set(next_leaf)
        out_height = out_height.at[node].set(0)
        return (left, right, out_id, out_height, children, depths, stack_node,
                sp, stack_tag, next_leaf + 1, merge_idx)

      def internal_case(st2):
        (left, right, out_id, out_height, children, depths, stack_node, sp,
         stack_tag, next_leaf, merge_idx) = st2
        left_node = left[node]
        right_node = right[node]
        stack_node = stack_node.at[sp].set(node)
        stack_tag = stack_tag.at[sp].set(1)
        sp = sp + 1
        stack_node = stack_node.at[sp].set(right_node)
        stack_tag = stack_tag.at[sp].set(0)
        sp = sp + 1
        stack_node = stack_node.at[sp].set(left_node)
        stack_tag = stack_tag.at[sp].set(0)
        sp = sp + 1
        return (left, right, out_id, out_height, children, depths, stack_node,
                sp, stack_tag, next_leaf, merge_idx)

      return jax.lax.cond(is_leaf, leaf_case, internal_case, st)

    def combine_node(st):
      (left, right, out_id, out_height, children, depths, stack_node, sp,
       stack_tag, next_leaf, merge_idx) = st
      left_node = left[node]
      right_node = right[node]
      left_id = out_id[left_node]
      right_id = out_id[right_node]
      left_height = out_height[left_node]
      right_height = out_height[right_node]
      depth = jnp.maximum(left_height, right_height)

      children = children.at[merge_idx, 0].set(left_id)
      children = children.at[merge_idx, 1].set(right_id)
      depths = depths.at[merge_idx].set(depth)
      out_id = out_id.at[node].set(jnp.int32(length) + merge_idx)
      out_height = out_height.at[node].set(depth + 1)
      return (left, right, out_id, out_height, children, depths, stack_node,
              sp, stack_tag, next_leaf, merge_idx + 1)

    next_state = (left, right, out_id, out_height, children, depths,
                  stack_node, sp, stack_tag, next_leaf, merge_idx)
    return jax.lax.cond(tag == 0, enter_node, combine_node, next_state)

  state = (left, right, out_id, out_height, children, depths, stack_node, sp,
           stack_tag, next_leaf, merge_idx)
  final_state = jax.lax.while_loop(cond_fn, body_fn, state)
  return TreeSpec(children=final_state[4], depth=final_state[5])


def _normalize_mask(mask: jnp.ndarray) -> jnp.ndarray:
  mask = mask.astype(jnp.bool_)
  if mask.ndim == 3:
    return mask[..., 0]
  if mask.ndim == 2:
    return mask
  raise ValueError(f"Expected mask with ndim 2 or 3, got shape {mask.shape}.")


def _inside_haiku_transform() -> bool:
  try:
    hk.current_name()
  except ValueError:
    return False
  return True


def reduce_with_tree(
    leaves: jnp.ndarray,
    mask: jnp.ndarray,
    tree_spec: TreeSpec,
    merge_fn: Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray],
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Reduces a batch with one shared TreeSpec.

  Returns root values, root masks, all node values, and all node masks.
  """
  batch_size, length, embedding_dim = leaves.shape
  mask = _normalize_mask(mask)
  if length == 1:
    return leaves[:, 0, :], mask[:, 0], leaves, mask

  nodes = jnp.zeros((batch_size, 2 * length - 1, embedding_dim),
                    dtype=leaves.dtype)
  node_masks = jnp.zeros((batch_size, 2 * length - 1), dtype=jnp.bool_)
  nodes = nodes.at[:, :length, :].set(leaves)
  node_masks = node_masks.at[:, :length].set(mask)

  def body_fun(k, carry):
    nodes, node_masks = carry
    left_idx = tree_spec.children[k, 0]
    right_idx = tree_spec.children[k, 1]
    left_mask = node_masks[:, left_idx]
    right_mask = node_masks[:, right_idx]
    both_real = jnp.logical_and(left_mask, right_mask)
    left_only = jnp.logical_and(left_mask, jnp.logical_not(right_mask))
    right_only = jnp.logical_and(jnp.logical_not(left_mask), right_mask)
    parent_mask = jnp.logical_or(left_mask, right_mask)

    left_value = nodes[:, left_idx, :] * left_mask[:, None].astype(leaves.dtype)
    right_value = nodes[:, right_idx, :] * right_mask[:, None].astype(leaves.dtype)
    merged = merge_fn(left_value, right_value, tree_spec.depth[k])
    parent = jnp.where(both_real[:, None], merged, jnp.zeros_like(merged))
    parent = jnp.where(left_only[:, None], left_value, parent)
    parent = jnp.where(right_only[:, None], right_value, parent)
    parent = parent * parent_mask[:, None].astype(leaves.dtype)

    parent_idx = length + k
    nodes = nodes.at[:, parent_idx, :].set(parent)
    node_masks = node_masks.at[:, parent_idx].set(parent_mask)
    return nodes, node_masks

  loop = hk.fori_loop if _inside_haiku_transform() else jax.lax.fori_loop
  nodes, node_masks = loop(
      0, length - 1, body_fun, (nodes, node_masks))
  root_idx = 2 * length - 2
  return nodes[:, root_idx, :], node_masks[:, root_idx], nodes, node_masks


class RTLDRU(hk.Module):
  """LDRU layer evaluated on explicit ordered binary tree schedules."""

  def __init__(self, config: RTLDRUConfig):
    super().__init__(name="rt_ldru")
    self._config = config
    self.inner_norm = hk.LayerNorm(
        axis=-1, create_scale=True, create_offset=True, name="inner_norm")
    self.binary_operator = config.operator(
        config.embedding_dim,
        activation=config.activation,
        dropout_rate=config.dropout_prob)
    init = hk.initializers.VarianceScaling(
        config.emb_init_scale, "fan_avg", "truncated_normal")
    self.fc_0 = hk.Linear(
        config.embedding_dim * config.widening_factor, w_init=init)
    self.fc_1 = hk.Linear(config.embedding_dim, w_init=init)
    self.fc = hk.Sequential([self.fc_0, config.activation, self.fc_1])

  def _tree_spec(self, length: int) -> TreeSpec:
    if length == 1:
      return make_balanced_tree_spec(length)
    mode = self._config.tree_mode
    if mode == "balanced":
      return make_balanced_tree_spec(length)
    if mode == "random":
      return make_random_tree_spec(length, hk.next_rng_key())
    if mode == "mixed":
      choice_key = hk.next_rng_key()
      tree_key = hk.next_rng_key()
      use_random = jax.random.bernoulli(
          choice_key, p=self._config.random_tree_prob)

      def random_branch(_):
        return make_random_tree_spec(length, tree_key)

      def balanced_branch(_):
        return make_balanced_tree_spec(length)

      return jax.lax.cond(use_random, random_branch, balanced_branch, None)
    raise ValueError(
        f"Unsupported tree_mode '{mode}'. Expected balanced, random, or mixed.")

  def __call__(
      self,
      h: jnp.ndarray,
      mask: Optional[chex.Array] = None,
  ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    batch_size, length, _ = h.shape
    del batch_size
    if mask is None:
      mask = jnp.ones(h.shape[:2] + (1,), dtype=jnp.bool_)
    mask = mask.astype(jnp.bool_)
    h = h * mask.astype(h.dtype)

    def merge_fn(left: jnp.ndarray, right: jnp.ndarray, depth: jnp.ndarray):
      pairs = jnp.stack([left, right], axis=1)
      del depth
      update = self.binary_operator(pairs)
      out = self.fc(update) + update
      out = self.inner_norm(out)
      out = hk.dropout(hk.next_rng_key(), self._config.dropout_prob, out)
      return out

    tree_spec = self._tree_spec(length)
    root, _, all_nodes, all_masks = reduce_with_tree(
        h, mask, tree_spec, merge_fn)
    return root[:, None, :], all_nodes, all_masks[:, :, None]


class RTLDRUEncoder(hk.Module):
  """Encoder front-end plus TreeSpec-backed LDRU reductions."""

  def __init__(self, config: RTLDRUConfig, name: Optional[str] = None):
    super().__init__(name=name)
    self._config = config
    self.init_norm = hk.LayerNorm(
        axis=-1, create_scale=True, create_offset=True, name="init_norm")

  def __call__(self, x: jnp.ndarray, pad_id=None) -> chex.Array:
    embs_init = hk.initializers.VarianceScaling(
        self._config.emb_init_scale, "fan_avg", "truncated_normal")
    if x.ndim == 2:
      embeddings = hk.Embed(
          vocab_size=self._config.vocab_size,
          embed_dim=self._config.embedding_dim,
          w_init=embs_init)(x)
    elif x.ndim == 3:
      if self._config.use_embeddings:
        embeddings = hk.Linear(
            self._config.embedding_dim, with_bias=False, w_init=embs_init)(x)
      else:
        embeddings = x
    else:
      raise ValueError(f"unexpected x.ndim={x.ndim}")

    batch_size, length, _ = embeddings.shape
    if pad_id is None:
      mask = jnp.ones((batch_size, length), dtype=jnp.bool_)
    elif x.ndim == 2:
      mask = x != pad_id
    else:
      mask = x[..., pad_id] != 1
    mask = mask[:, :, None]

    h = embeddings * mask.astype(embeddings.dtype)
    h = self.init_norm(h)
    residual = h
    h = hk.Linear(self._config.embedding_dim * self._config.widening_factor)(h)
    h = self._config.activation(h)
    h = hk.Linear(self._config.embedding_dim)(h) + residual
    h = hk.dropout(hk.next_rng_key(), self._config.dropout_prob, h)
    h = h * mask.astype(h.dtype)

    layers = [RTLDRU(self._config) for _ in range(self._config.num_layers)]
    all_nodes = h
    all_masks = mask
    for i, layer in enumerate(layers):
      h_new, all_nodes, all_masks = layer(h, mask)
      if i == self._config.num_layers - 1:
        h = h_new
      else:
        h_new = jnp.repeat(h_new, length, axis=1)
        h = jnp.concatenate([h, h_new], axis=-1)
        h = hk.Linear(self._config.embedding_dim)(h)
        h = h * mask.astype(h.dtype)

    return h, all_nodes, all_masks


def make_rt_ldru(
    output_size: int,
    embedding_dim: int,
    return_all_outputs: bool = False,
    num_layers: Optional[int] = 1,
    binary_operator: hk.Module = BinaryOperator,
    return_embeddings: bool = False,
    tree_mode: str = "mixed",
    random_tree_prob: float = 0.5,
    **kwargs,
) -> Callable[[chex.Array], chex.Array]:
  """Returns a TreeSpec-backed MLP LDRU encoder model."""
  if binary_operator is not BinaryOperator:
    raise ValueError("rt_ldru v1 supports only the MLP BinaryOperator.")

  config = RTLDRUConfig(
      output_size=output_size,
      embedding_dim=embedding_dim,
      dropout_prob=kwargs["dropout_prob"] if "dropout_prob" in kwargs else 0.0,
      num_layers=1 if num_layers is None else num_layers,
      operator=binary_operator,
      vocab_size=kwargs["vocab_size"] if "vocab_size" in kwargs else None,
      activation=kwargs["activation"] if "activation" in kwargs else jnn.relu,
      tree_mode=tree_mode,
      random_tree_prob=random_tree_prob,
  )

  def rt_ldru(inputs: chex.Array, pad_id=None) -> chex.Array:
    outputs, all_nodes, all_masks = RTLDRUEncoder(
        config, name="rt_ldru_encoder")(inputs, pad_id=pad_id)
    if not return_all_outputs:
      outputs = outputs[:, 0, :]
    prediction = hk.Linear(output_size, name="classifier")(outputs)
    if return_embeddings:
      return prediction, all_nodes, all_masks
    return prediction

  return rt_ldru
