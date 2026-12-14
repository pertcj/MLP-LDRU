"""Core utilities for evaluating LDRU tree-shape sensitivity."""

import gzip
import json
import os
import pickle
import random
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Tuple

import haiku as hk
import haiku.data_structures as hkd
import jax
import jax.numpy as jnp
import numpy as np

from mlp_ldru.models.ldru_v2 import (
    BinaryOperator,
    ElementwiseSum,
    GatedSum,
    GRCOperator,
    LinearCat,
)
from mlp_ldru.training import constants


class UnsupportedCheckpointError(ValueError):
    """Raised when a checkpoint is not a supported current LDRU layout."""


class TreeSpec(NamedTuple):
    children: jnp.ndarray
    depth: jnp.ndarray


VALID_TREE_MODES = ("balanced", "random", "sequential")
DEFAULT_TREE_MODES = ("balanced", "random", "sequential")
OPERATOR_CLASSES = {
    "MLP": BinaryOperator,
    "GRC": GRCOperator,
    "ElementwiseSum": ElementwiseSum,
    "LinearCat": LinearCat,
    "GatedSum": GatedSum,
}


@dataclass(frozen=True)
class ModelInfo:
    architecture: str
    operator: str
    input_dim: int
    embedding_dim: int
    output_dim: int
    activation: str
    exact_tree_lengths: bool


@dataclass(frozen=True)
class CheckpointLayout:
    architecture: str
    encoder_prefix: str
    reducer_prefix: str
    exact_tree_lengths: bool


@dataclass(frozen=True)
class LDRUEvaluator:
    params: hk.Params
    info: ModelInfo
    preprocess_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]
    merge_fn: Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray]
    classifier_fn: Callable[[jnp.ndarray], jnp.ndarray]


def activation_from_name(name: str) -> Callable[[jnp.ndarray], jnp.ndarray]:
    if name == "relu":
        return jax.nn.relu
    if name == "silu":
        return jax.nn.silu
    raise ValueError(f"Unsupported activation '{name}'. Expected 'relu' or 'silu'.")


def load_hk_params(path: str) -> hk.Params:
    with open(path, "rb") as f:
        obj = pickle.load(f)

    if isinstance(obj, Mapping):
        for key in ("params", "model_params", "ema_params", "state_dict"):
            if key in obj and isinstance(obj[key], Mapping):
                obj = obj[key]
                break

    if not isinstance(obj, Mapping):
        raise UnsupportedCheckpointError(
            f"{path} did not contain a Haiku parameter mapping."
        )

    return hkd.to_immutable_dict(obj)


def load_eval_data(data_dir: str) -> Dict[int, List[Mapping[str, jnp.ndarray]]]:
    gz_path = os.path.join(data_dir, "evaluation_data.pkl.gz")
    pkl_path = os.path.join(data_dir, "evaluation_data.pkl")
    if os.path.exists(gz_path):
        open_fn = gzip.open
        data_path = gz_path
    elif os.path.exists(pkl_path):
        open_fn = open
        data_path = pkl_path
    else:
        raise FileNotFoundError(f"No evaluation_data.pkl(.gz) found in {data_dir}")

    with open_fn(data_path, "rb") as f:
        raw = pickle.load(f)

    return {
        int(length): [
            {key: jnp.asarray(value) for key, value in batch.items()}
            for batch in batches
        ]
        for length, batches in raw.items()
    }


def load_eval_metadata(data_dir: str) -> Dict[str, Any]:
    metadata_path = os.path.join(data_dir, "metadata.pkl")
    with open(metadata_path, "rb") as f:
        return pickle.load(f)


def make_task(task_name: str, task_kwargs: Optional[Mapping[str, Any]] = None):
    if task_name not in constants.TASK_BUILDERS:
        raise ValueError(
            f"Unknown task '{task_name}'. Available tasks: "
            f"{sorted(constants.TASK_BUILDERS)}"
        )
    return constants.TASK_BUILDERS[task_name](**dict(task_kwargs or {}))


def sample_eval_batches(
    task: Any,
    *,
    length: int,
    batch_size: int,
    rng_key: jax.Array,
) -> List[Mapping[str, jnp.ndarray]]:
    return [task.sample_batch(rng_key, batch_size=batch_size, length=length)]


def make_range_evaluation_batch_source(
    task: Any,
    *,
    total_batch_size: int = 512,
    sub_batch_size: int = 64,
    seed: int = 1,
) -> Callable[[int, jax.Array], List[Mapping[str, jnp.ndarray]]]:
    """Return batches sampled with range_evaluation_sample's RNG sequence.

    The standard evaluator consumes one Haiku RNG key for task sampling and one
    more for model.apply on every sub-batch. The second key is discarded here so
    later sampled sequences match the full evaluator.
    """
    if total_batch_size % sub_batch_size != 0:
        raise ValueError("total_batch_size must be divisible by sub_batch_size.")

    random.seed(seed)
    np.random.seed(seed)
    rng_seq = hk.PRNGSequence(seed)
    expected_length = 1
    num_sub_batches = total_batch_size // sub_batch_size

    def batches_for_length(
        length: int,
        rng_key: jax.Array,
    ) -> List[Mapping[str, jnp.ndarray]]:
        nonlocal expected_length
        del rng_key
        if length != expected_length:
            raise ValueError(
                "Range-evaluation sampling must be called in increasing length "
                f"order without gaps; expected length {expected_length}, got {length}."
            )
        if length % 32 == 0:
            jax.clear_caches()

        batches = []
        for _ in range(num_sub_batches):
            batches.append(
                task.sample_batch(
                    next(rng_seq), batch_size=sub_batch_size, length=length
                )
            )
            next(rng_seq)
        expected_length += 1
        return batches

    return batches_for_length


def labels_from_output(output: jnp.ndarray) -> jnp.ndarray:
    if output.ndim > 1:
        return jnp.argmax(output, axis=-1).astype(jnp.int32)
    return output.astype(jnp.int32)


def parse_tree_modes(value: str) -> Tuple[str, ...]:
    modes = tuple(mode.strip() for mode in value.split(",") if mode.strip())
    if not modes:
        raise ValueError("--tree-modes must include at least one mode.")
    invalid = [mode for mode in modes if mode not in VALID_TREE_MODES]
    if invalid:
        raise ValueError(
            f"Unsupported tree mode(s): {invalid}. Expected modes from "
            f"{list(VALID_TREE_MODES)}."
        )
    if len(set(modes)) != len(modes):
        raise ValueError("--tree-modes must not contain duplicates.")
    return modes


def make_balanced_tree_spec(length: int) -> TreeSpec:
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


def make_sequential_tree_spec(length: int) -> TreeSpec:
    if length < 1:
        raise ValueError("length must be >= 1")
    if length == 1:
        return TreeSpec(
            children=jnp.zeros((0, 2), dtype=jnp.int32),
            depth=jnp.zeros((0,), dtype=jnp.int32),
        )

    children = []
    depths = []
    for merge_idx in range(length - 1):
        if merge_idx == 0:
            children.append([0, 1])
        else:
            previous_internal = length + merge_idx - 1
            next_leaf = merge_idx + 1
            children.append([previous_internal, next_leaf])
        depths.append(merge_idx)

    return TreeSpec(
        children=jnp.asarray(children, dtype=jnp.int32),
        depth=jnp.asarray(depths, dtype=jnp.int32),
    )


@partial(jax.jit, static_argnames=("length",))
def make_random_tree_spec(length: int, rng_key: jax.Array) -> TreeSpec:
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
            pick_key, shape=(), minval=0, maxval=node_count, dtype=jnp.int32
        )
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
            old_node == root, rewire_root, rewire_nonroot, (left, right, root)
        )

        return key, left, right, parent, root, node_count + 2

    state = (rng_key, left, right, parent, root, node_count)
    key, left, right, parent, root, node_count = jax.lax.fori_loop(
        0, length - 1, grow_step, state
    )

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
        (
            left,
            right,
            out_id,
            out_height,
            children,
            depths,
            stack_node,
            sp,
            stack_tag,
            next_leaf,
            merge_idx,
        ) = state
        sp = sp - 1
        node = stack_node[sp]
        tag = stack_tag[sp]
        is_leaf = left[node] < 0

        def enter_node(st):
            (
                left,
                right,
                out_id,
                out_height,
                children,
                depths,
                stack_node,
                sp,
                stack_tag,
                next_leaf,
                merge_idx,
            ) = st

            def leaf_case(st2):
                (
                    left,
                    right,
                    out_id,
                    out_height,
                    children,
                    depths,
                    stack_node,
                    sp,
                    stack_tag,
                    next_leaf,
                    merge_idx,
                ) = st2
                out_id = out_id.at[node].set(next_leaf)
                out_height = out_height.at[node].set(0)
                return (
                    left,
                    right,
                    out_id,
                    out_height,
                    children,
                    depths,
                    stack_node,
                    sp,
                    stack_tag,
                    next_leaf + 1,
                    merge_idx,
                )

            def internal_case(st2):
                (
                    left,
                    right,
                    out_id,
                    out_height,
                    children,
                    depths,
                    stack_node,
                    sp,
                    stack_tag,
                    next_leaf,
                    merge_idx,
                ) = st2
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
                return (
                    left,
                    right,
                    out_id,
                    out_height,
                    children,
                    depths,
                    stack_node,
                    sp,
                    stack_tag,
                    next_leaf,
                    merge_idx,
                )

            return jax.lax.cond(is_leaf, leaf_case, internal_case, st)

        def combine_node(st):
            (
                left,
                right,
                out_id,
                out_height,
                children,
                depths,
                stack_node,
                sp,
                stack_tag,
                next_leaf,
                merge_idx,
            ) = st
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
            return (
                left,
                right,
                out_id,
                out_height,
                children,
                depths,
                stack_node,
                sp,
                stack_tag,
                next_leaf,
                merge_idx + 1,
            )

        next_state = (
            left,
            right,
            out_id,
            out_height,
            children,
            depths,
            stack_node,
            sp,
            stack_tag,
            next_leaf,
            merge_idx,
        )
        return jax.lax.cond(tag == 0, enter_node, combine_node, next_state)

    state = (
        left,
        right,
        out_id,
        out_height,
        children,
        depths,
        stack_node,
        sp,
        stack_tag,
        next_leaf,
        merge_idx,
    )
    final_state = jax.lax.while_loop(cond_fn, body_fn, state)
    children = final_state[4]
    depths = final_state[5]
    return TreeSpec(children=children, depth=depths)


def next_power_of_two(value: int) -> int:
    if value < 1:
        raise ValueError("value must be >= 1")
    return 1 << int(np.ceil(np.log2(value)))


def reduce_with_tree_single(
    leaves: jnp.ndarray,
    leaf_mask: jnp.ndarray,
    tree_spec: TreeSpec,
    merge_fn: Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray],
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    length, embedding_dim = leaves.shape
    nodes = jnp.zeros((2 * length - 1, embedding_dim), dtype=leaves.dtype)
    masks = jnp.zeros((2 * length - 1,), dtype=jnp.bool_)
    nodes = nodes.at[:length].set(leaves)
    masks = masks.at[:length].set(leaf_mask.astype(jnp.bool_))

    def body_fun(k, carry):
        nodes, masks = carry
        left_idx = tree_spec.children[k, 0]
        right_idx = tree_spec.children[k, 1]
        left_mask = masks[left_idx]
        right_mask = masks[right_idx]
        left_value = nodes[left_idx] * left_mask.astype(leaves.dtype)
        right_value = nodes[right_idx] * right_mask.astype(leaves.dtype)
        parent = merge_fn(left_value, right_value, tree_spec.depth[k])
        parent_mask = jnp.logical_or(left_mask, right_mask)
        parent = parent * parent_mask.astype(leaves.dtype)
        parent_idx = length + k
        nodes = nodes.at[parent_idx].set(parent)
        masks = masks.at[parent_idx].set(parent_mask)
        return nodes, masks

    nodes, masks = jax.lax.fori_loop(0, length - 1, body_fun, (nodes, masks))
    root_idx = 2 * length - 2
    return nodes[root_idx], masks[root_idx]


def reduce_with_tree(
    leaves: jnp.ndarray,
    mask: jnp.ndarray,
    tree_spec: TreeSpec,
    merge_fn: Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray],
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    return jax.vmap(
        lambda leaf_row, mask_row: reduce_with_tree_single(
            leaf_row, mask_row, tree_spec, merge_fn
        ),
        in_axes=(0, 0),
    )(leaves, mask)


def reduce_with_tree_single_identity(
    leaves: jnp.ndarray,
    leaf_mask: jnp.ndarray,
    tree_spec: TreeSpec,
    merge_fn: Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray],
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    length, embedding_dim = leaves.shape
    nodes = jnp.zeros((2 * length - 1, embedding_dim), dtype=leaves.dtype)
    masks = jnp.zeros((2 * length - 1,), dtype=jnp.bool_)
    nodes = nodes.at[:length].set(leaves)
    masks = masks.at[:length].set(leaf_mask.astype(jnp.bool_))

    def body_fun(k, carry):
        nodes, masks = carry
        left_idx = tree_spec.children[k, 0]
        right_idx = tree_spec.children[k, 1]
        left_mask = masks[left_idx]
        right_mask = masks[right_idx]
        both_real = jnp.logical_and(left_mask, right_mask)
        left_only = jnp.logical_and(left_mask, jnp.logical_not(right_mask))
        right_only = jnp.logical_and(jnp.logical_not(left_mask), right_mask)
        parent_mask = jnp.logical_or(left_mask, right_mask)

        left_value = nodes[left_idx] * left_mask.astype(leaves.dtype)
        right_value = nodes[right_idx] * right_mask.astype(leaves.dtype)
        merged = merge_fn(left_value, right_value, tree_spec.depth[k])
        parent = jnp.where(both_real, merged, jnp.zeros_like(merged))
        parent = jnp.where(left_only, left_value, parent)
        parent = jnp.where(right_only, right_value, parent)
        parent = parent * parent_mask.astype(leaves.dtype)

        parent_idx = length + k
        nodes = nodes.at[parent_idx].set(parent)
        masks = masks.at[parent_idx].set(parent_mask)
        return nodes, masks

    nodes, masks = jax.lax.fori_loop(0, length - 1, body_fun, (nodes, masks))
    root_idx = 2 * length - 2
    return nodes[root_idx], masks[root_idx]


def reduce_with_tree_identity(
    leaves: jnp.ndarray,
    mask: jnp.ndarray,
    tree_spec: TreeSpec,
    merge_fn: Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray],
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    return jax.vmap(
        lambda leaf_row, mask_row: reduce_with_tree_single_identity(
            leaf_row, mask_row, tree_spec, merge_fn
        ),
        in_axes=(0, 0),
    )(leaves, mask)


def _linear(x: jnp.ndarray, params: Mapping[str, jnp.ndarray]) -> jnp.ndarray:
    y = jnp.einsum("...e,ed->...d", x, params["w"])
    if "b" in params:
        y = y + params["b"]
    return y


def _layer_norm(
    x: jnp.ndarray,
    params: Mapping[str, jnp.ndarray],
    eps: float = 1e-5,
) -> jnp.ndarray:
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return ((x - mean) / jnp.sqrt(var + eps)) * params["scale"] + params["offset"]


def _require_key(md: Mapping[str, Any], key: str) -> Mapping[str, jnp.ndarray]:
    if key not in md:
        raise UnsupportedCheckpointError(f"Missing expected LDRU key: {key}")
    return md[key]


def detect_checkpoint_layout(params: hk.Params) -> CheckpointLayout:
    md = hkd.to_mutable_dict(params)
    if "linear" in md or "ldru_encoder/ldru/linear" in md:
        raise UnsupportedCheckpointError(
            "Unsupported legacy LDRU checkpoint layout. Expected current "
            "LDRU keys with classifier and ldru_encoder/~/init_norm."
        )

    candidates = (
        CheckpointLayout(
            architecture="ldru",
            encoder_prefix="ldru_encoder",
            reducer_prefix="ldru_encoder/ldru/~/",
            exact_tree_lengths=False,
        ),
        CheckpointLayout(
            architecture="rt_ldru",
            encoder_prefix="rt_ldru_encoder",
            reducer_prefix="rt_ldru_encoder/rt_ldru/~/",
            exact_tree_lengths=True,
        ),
        CheckpointLayout(
            architecture="rt_ldru",
            encoder_prefix="tree_ldru_encoder",
            reducer_prefix="tree_ldru_encoder/tree_ldru/~/",
            exact_tree_lengths=True,
        ),
    )
    for layout in candidates:
        required = (
            "classifier",
            f"{layout.encoder_prefix}/linear",
            f"{layout.encoder_prefix}/linear_1",
            f"{layout.encoder_prefix}/linear_2",
            f"{layout.encoder_prefix}/~/init_norm",
            f"{layout.reducer_prefix}inner_norm",
            f"{layout.reducer_prefix}linear",
            f"{layout.reducer_prefix}linear_1",
        )
        if all(key in md for key in required):
            return layout

    raise UnsupportedCheckpointError(
        "Could not detect checkpoint architecture. Expected LDRU keys under "
        "ldru_encoder/... or rt_ldru keys under rt_ldru_encoder/..."
    )


def validate_current_ldru_layout(params: hk.Params) -> None:
    detect_checkpoint_layout(params)


def detect_operator(params: hk.Params, requested: str = "auto") -> str:
    """Infer the operator, including parameter-free ElementwiseSum checkpoints."""
    md = hkd.to_mutable_dict(params)
    detected = [
        name for name, operator_class in OPERATOR_CLASSES.items()
        if any(operator_class.__name__ in key.split("/") for key in md)
    ]
    if not detected:
        detected = ["ElementwiseSum"]
    if requested != "auto":
        if requested not in OPERATOR_CLASSES:
            raise ValueError(f"Unsupported operator '{requested}'.")
        if requested not in detected:
            raise UnsupportedCheckpointError(
                f"Requested {requested} but checkpoint operator is {', '.join(detected)}."
            )
        return requested
    if len(detected) == 1:
        return detected[0]
    raise UnsupportedCheckpointError(
        f"Could not uniquely detect operator among {', '.join(detected)}; "
        "pass --operator explicitly."
    )


def infer_model_info(
    params: hk.Params,
    *,
    activation_name: str,
    operator: str,
    layout: CheckpointLayout,
) -> ModelInfo:
    md = hkd.to_mutable_dict(params)
    embedding = _require_key(md, f"{layout.encoder_prefix}/linear")["w"]
    classifier = _require_key(md, "classifier")["w"]
    return ModelInfo(
        architecture=layout.architecture,
        operator=operator,
        input_dim=int(embedding.shape[0]),
        embedding_dim=int(embedding.shape[1]),
        output_dim=int(classifier.shape[1]),
        activation=activation_name,
        exact_tree_lengths=layout.exact_tree_lengths,
    )


def extract_and_relabel_operator(params: hk.Params, module_name: str) -> hk.Params:
    md = hkd.to_mutable_dict(params)
    candidates = [key for key in md if module_name in key]
    if not candidates:
        raise UnsupportedCheckpointError(f"No params found for {module_name}.")
    prefix = candidates[0][: candidates[0].rfind(module_name) + len(module_name)]

    relabeled = {}
    for module_path, leaf in md.items():
        if module_path.startswith(prefix):
            suffix = module_path[len(prefix) :].lstrip("/")
            relabeled[f"{module_name}/{suffix}" if suffix else module_name] = leaf
    return hkd.to_immutable_dict(relabeled)


def build_preprocess_fn(
    params: hk.Params,
    activation: Callable[[jnp.ndarray], jnp.ndarray],
    layout: CheckpointLayout,
) -> Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    md = hkd.to_mutable_dict(params)
    embedding = _require_key(md, f"{layout.encoder_prefix}/linear")
    init_norm = _require_key(md, f"{layout.encoder_prefix}/~/init_norm")
    linear_1 = _require_key(md, f"{layout.encoder_prefix}/linear_1")
    linear_2 = _require_key(md, f"{layout.encoder_prefix}/linear_2")

    def preprocess(x_onehot: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
        h = _linear(x_onehot, embedding)
        h = _layer_norm(h, init_norm)
        residual = h
        h = _linear(h, linear_1)
        h = activation(h)
        h = _linear(h, linear_2) + residual
        return h * mask[..., None].astype(h.dtype)

    return preprocess


def build_merge_fn(
    params: hk.Params,
    *,
    operator: str,
    activation: Callable[[jnp.ndarray], jnp.ndarray],
    embedding_dim: int,
    layout: CheckpointLayout,
) -> Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray]:
    md = hkd.to_mutable_dict(params)
    prefix = layout.reducer_prefix
    fc_0 = _require_key(md, prefix + "linear")
    fc_1 = _require_key(md, prefix + "linear_1")
    inner_norm = _require_key(md, prefix + "inner_norm")

    if operator not in OPERATOR_CLASSES:
        raise ValueError(f"Unsupported operator '{operator}'.")
    operator_class = OPERATOR_CLASSES[operator]
    op_params = (
        hkd.to_immutable_dict({})
        if operator == "ElementwiseSum"
        else extract_and_relabel_operator(params, operator_class.__name__)
    )
    operator_activation = activation if layout.architecture == "rt_ldru" else jax.nn.relu

    def op_forward(pairs):
        op = operator_class(
            embedding_dim, activation=operator_activation, dropout_rate=0.0
        )
        return op(pairs)

    op_t = hk.transform(op_forward)

    def merge(x: jnp.ndarray, y: jnp.ndarray, depth: jnp.ndarray) -> jnp.ndarray:
        del depth
        pairs = jnp.stack([x, y], axis=0)
        update = op_t.apply(op_params, jax.random.PRNGKey(0), pairs)
        out = _linear(activation(_linear(update, fc_0)), fc_1) + update
        return _layer_norm(out, inner_norm)

    return merge


def build_classifier_fn(params: hk.Params) -> Callable[[jnp.ndarray], jnp.ndarray]:
    classifier = hkd.to_mutable_dict(params)["classifier"]

    def classify(root: jnp.ndarray) -> jnp.ndarray:
        return _linear(root, classifier)

    return classify


def build_evaluator(
    params: hk.Params,
    *,
    activation_name: str,
    operator: str = "auto",
) -> LDRUEvaluator:
    layout = detect_checkpoint_layout(params)
    detected_operator = detect_operator(params, requested=operator)
    if layout.architecture == "rt_ldru" and detected_operator != "MLP":
        raise UnsupportedCheckpointError("rt_ldru evaluation supports only MLP.")
    activation = activation_from_name(activation_name)
    info = infer_model_info(
        params,
        activation_name=activation_name,
        operator=detected_operator,
        layout=layout,
    )
    return LDRUEvaluator(
        params=params,
        info=info,
        preprocess_fn=build_preprocess_fn(params, activation, layout),
        merge_fn=build_merge_fn(
            params,
            operator=detected_operator,
            activation=activation,
            embedding_dim=info.embedding_dim,
            layout=layout,
        ),
        classifier_fn=build_classifier_fn(params),
    )


def evaluate_batch(
    evaluator: LDRUEvaluator,
    batch: Mapping[str, jnp.ndarray],
    *,
    rng_key: jax.Array,
    num_random_trees: int,
    tree_modes: Tuple[str, ...],
    balanced_cache: Dict[int, TreeSpec],
    sequential_cache: Dict[int, TreeSpec],
) -> Dict[str, float]:
    x = batch["input"]
    labels = labels_from_output(batch["output"])
    if x.ndim != 3:
        raise ValueError(f"Expected one-hot input with ndim=3, got shape {x.shape}.")
    batch_size, length, _ = x.shape
    eval_length = (
        int(length)
        if evaluator.info.exact_tree_lengths
        else next_power_of_two(int(length))
    )
    mask = jnp.ones(x.shape[:-1], dtype=jnp.bool_)
    if eval_length != length:
        x = jnp.pad(x, ((0, 0), (0, eval_length - length), (0, 0)))
        mask = jnp.pad(mask, ((0, 0), (0, eval_length - length)))
    if "balanced" in tree_modes and eval_length not in balanced_cache:
        balanced_cache[eval_length] = make_balanced_tree_spec(eval_length)
    if "sequential" in tree_modes and eval_length not in sequential_cache:
        sequential_cache[eval_length] = make_sequential_tree_spec(eval_length)
    random_keys = None
    if "random" in tree_modes:
        random_keys = jax.random.split(rng_key, batch_size * num_random_trees).reshape(
            batch_size, num_random_trees, 2
        )
    return aggregate_example_metrics(
        evaluate_padded_examples(
            evaluator,
            x=x,
            mask=mask,
            labels=labels,
            random_keys=random_keys,
            num_random_trees=num_random_trees,
            balanced_tree_spec=balanced_cache.get(eval_length),
            sequential_tree_spec=sequential_cache.get(eval_length),
            tree_modes=tree_modes,
        )
    )


def evaluate_padded_examples(
    evaluator: LDRUEvaluator,
    *,
    x: jnp.ndarray,
    mask: jnp.ndarray,
    labels: jnp.ndarray,
    random_keys: Optional[jnp.ndarray],
    num_random_trees: int,
    balanced_tree_spec: Optional[TreeSpec],
    sequential_tree_spec: Optional[TreeSpec],
    tree_modes: Tuple[str, ...],
) -> Dict[str, jnp.ndarray]:
    if x.ndim != 3:
        raise ValueError(f"Expected one-hot input with ndim=3, got shape {x.shape}.")
    if x.shape[-1] != evaluator.info.input_dim:
        raise ValueError(
            f"Input dim mismatch: batch has {x.shape[-1]}, model expects "
            f"{evaluator.info.input_dim}."
        )

    leaves = evaluator.preprocess_fn(x, mask)
    batch_size, length, _ = leaves.shape
    modes = set(tree_modes)
    if not modes:
        raise ValueError("At least one tree mode must be selected.")

    exact_lengths = evaluator.info.exact_tree_lengths
    reduce_batch = reduce_with_tree_identity if exact_lengths else reduce_with_tree
    reduce_single = (
        reduce_with_tree_single_identity if exact_lengths else reduce_with_tree_single
    )

    def logits_for_tree(tree_spec: Optional[TreeSpec]) -> jnp.ndarray:
        if length == 1:
            return evaluator.classifier_fn(leaves[:, 0, :])
        if tree_spec is None:
            raise ValueError("Missing TreeSpec for requested tree mode.")
        root, _ = reduce_batch(leaves, mask, tree_spec, evaluator.merge_fn)
        return evaluator.classifier_fn(root)

    metrics: Dict[str, jnp.ndarray] = {}
    logits_faithful = None
    pred_faithful = None
    faithful_correct = None

    if "balanced" in modes:
        logits_faithful = logits_for_tree(balanced_tree_spec)
        pred_faithful = jnp.argmax(logits_faithful, axis=-1)
        faithful_correct = (pred_faithful == labels).astype(jnp.float32)
        metrics["faithful_acc"] = faithful_correct

    if "sequential" in modes:
        logits_sequential = logits_for_tree(sequential_tree_spec)
        pred_sequential = jnp.argmax(logits_sequential, axis=-1)
        sequential_correct = (pred_sequential == labels).astype(jnp.float32)
        metrics["sequential_acc"] = sequential_correct
        if pred_faithful is not None and logits_faithful is not None:
            metrics["sequential_minus_faithful"] = (
                sequential_correct - faithful_correct
            )
            metrics["sequential_disagreement"] = (
                pred_sequential != pred_faithful
            ).astype(jnp.float32)
            metrics["sequential_js_div"] = _js_divergence_per_example(
                logits_sequential, logits_faithful
            )

    if "random" in modes:
        if random_keys is None:
            raise ValueError("random_keys is required when random mode is selected.")
        if length == 1:
            logits_base = logits_faithful
            if logits_base is None:
                logits_base = evaluator.classifier_fn(leaves[:, 0, :])
            pred_base = jnp.argmax(logits_base, axis=-1)
            logits_random = jnp.repeat(logits_base[:, None, :], num_random_trees, axis=1)
            pred_random = jnp.repeat(pred_base[:, None], num_random_trees, axis=1)
        else:
            specs = jax.vmap(lambda key: make_random_tree_spec(length, key))(
                random_keys.reshape(batch_size * num_random_trees, 2)
            )
            rand_children = specs.children.reshape(
                batch_size, num_random_trees, length - 1, 2
            )
            rand_depth = specs.depth.reshape(batch_size, num_random_trees, length - 1)

            roots_random, _ = jax.vmap(
                lambda leaf_row, mask_row, children_row, depth_row: jax.vmap(
                    lambda children, depth: reduce_single(
                        leaf_row,
                        mask_row,
                        TreeSpec(children, depth),
                        evaluator.merge_fn,
                    )
                )(children_row, depth_row),
                in_axes=(0, 0, 0, 0),
            )(leaves, mask, rand_children, rand_depth)
            logits_random = evaluator.classifier_fn(roots_random)
            pred_random = jnp.argmax(logits_random, axis=-1)

        random_acc = jnp.mean(pred_random == labels[:, None], axis=1)
        metrics["random_acc"] = random_acc
        if pred_faithful is not None and logits_faithful is not None:
            random_disagreement = jnp.mean(
                pred_random != pred_faithful[:, None], axis=1
            )
            metrics["random_minus_faithful"] = random_acc - faithful_correct
            metrics["random_disagreement"] = random_disagreement
            metrics["js_div"] = _js_divergence_per_example(
                logits_random, logits_faithful[:, None, :]
            )

    return metrics


def _js_divergence_per_example(
    logits: jnp.ndarray,
    reference_logits: jnp.ndarray,
) -> jnp.ndarray:
    eps = 1e-8
    p = jax.nn.softmax(logits, axis=-1)
    q = jax.nn.softmax(reference_logits, axis=-1)
    midpoint = 0.5 * (p + q)
    js_div = 0.5 * (
        jnp.sum(p * (jnp.log(p + eps) - jnp.log(midpoint + eps)), axis=-1)
        + jnp.sum(q * (jnp.log(q + eps) - jnp.log(midpoint + eps)), axis=-1)
    )
    if js_div.ndim > 1:
        return jnp.mean(js_div, axis=tuple(range(1, js_div.ndim)))
    return js_div


def aggregate_example_metrics(metrics: Mapping[str, jnp.ndarray]) -> Dict[str, float]:
    if not metrics:
        raise ValueError("Cannot aggregate an empty metric set.")
    num_examples = int(next(iter(metrics.values())).shape[0])
    aggregated = {key: float(jnp.mean(value)) for key, value in metrics.items()}
    aggregated["num_examples"] = num_examples
    return aggregated


def aggregate_metrics(batch_results: Iterable[Dict[str, float]]) -> Dict[str, float]:
    results = list(batch_results)
    if not results:
        raise ValueError("Cannot aggregate an empty result set.")
    total = sum(item["num_examples"] for item in results)
    metrics = tuple(key for key in results[0] if key != "num_examples")
    for item in results[1:]:
        item_metrics = tuple(key for key in item if key != "num_examples")
        if item_metrics != metrics:
            raise ValueError(
                f"Inconsistent metric keys across batches: {metrics} vs {item_metrics}"
            )
    aggregated = {
        metric: float(
            sum(item[metric] * item["num_examples"] for item in results) / total
        )
        for metric in metrics
    }
    aggregated["num_examples"] = int(total)
    return aggregated


def evaluate_lengths(
    evaluator: LDRUEvaluator,
    *,
    lengths: Iterable[int],
    batches_for_length: Callable[[int, jax.Array], List[Mapping[str, jnp.ndarray]]],
    seed: int,
    num_random_trees: int,
    tree_modes: Tuple[str, ...] = DEFAULT_TREE_MODES,
) -> Dict[str, Dict[str, float]]:
    rng = jax.random.PRNGKey(seed)
    balanced_cache: Dict[int, TreeSpec] = {}
    sequential_cache: Dict[int, TreeSpec] = {}
    by_length = {}
    for length in lengths:
        data_key, tree_key, rng = jax.random.split(rng, 3)
        batches = batches_for_length(int(length), data_key)
        batch_keys = jax.random.split(tree_key, len(batches))
        by_length[str(int(length))] = aggregate_metrics(
            evaluate_batch(
                evaluator,
                batch,
                rng_key=batch_key,
                num_random_trees=num_random_trees,
                tree_modes=tree_modes,
                balanced_cache=balanced_cache,
                sequential_cache=sequential_cache,
            )
            for batch, batch_key in zip(batches, batch_keys)
        )
    return by_length


def evaluate_lengths_bucketed(
    evaluator: LDRUEvaluator,
    *,
    lengths: Iterable[int],
    batches_for_length: Callable[[int, jax.Array], List[Mapping[str, jnp.ndarray]]],
    seed: int,
    num_random_trees: int,
    max_bucket_examples: int = 1024,
    tree_modes: Tuple[str, ...] = DEFAULT_TREE_MODES,
) -> Dict[str, Dict[str, float]]:
    if max_bucket_examples < 1:
        raise ValueError("max_bucket_examples must be >= 1.")

    def chunk_size_for_bucket(bucket_length: int) -> int:
        if bucket_length <= 128:
            return max_bucket_examples
        if bucket_length <= 256:
            return int(max_bucket_examples * 0.5)
        return int(max_bucket_examples * 0.25)

    rng = jax.random.PRNGKey(seed)
    buckets: Dict[int, List[Dict[str, Any]]] = {}
    for length in lengths:
        length = int(length)
        data_key, tree_key, rng = jax.random.split(rng, 3)
        batches = batches_for_length(length, data_key)
        batch_keys = jax.random.split(tree_key, len(batches))
        for batch, batch_key in zip(batches, batch_keys):
            x = batch["input"]
            labels = labels_from_output(batch["output"])
            bucket_length = (
                int(x.shape[1])
                if evaluator.info.exact_tree_lengths
                else next_power_of_two(int(x.shape[1]))
            )
            mask = jnp.ones(x.shape[:-1], dtype=jnp.bool_)
            if x.shape[1] != bucket_length:
                pad = bucket_length - x.shape[1]
                x = jnp.pad(x, ((0, 0), (0, pad), (0, 0)))
                mask = jnp.pad(mask, ((0, 0), (0, pad)))
            random_keys = None
            if "random" in tree_modes:
                random_keys = jax.random.split(
                    batch_key, x.shape[0] * num_random_trees
                ).reshape(x.shape[0], num_random_trees, 2)
            buckets.setdefault(bucket_length, []).append(
                {
                    "length": length,
                    "x": x,
                    "mask": mask,
                    "labels": labels,
                    "random_keys": random_keys,
                }
            )

    by_length_metrics: Dict[int, Dict[str, List[np.ndarray]]] = {}
    for bucket_length, items in buckets.items():
        x_all = jnp.concatenate([item["x"] for item in items], axis=0)
        mask_all = jnp.concatenate([item["mask"] for item in items], axis=0)
        labels_all = jnp.concatenate([item["labels"] for item in items], axis=0)
        random_keys_all = None
        if "random" in tree_modes:
            random_keys_all = jnp.concatenate(
                [item["random_keys"] for item in items], axis=0
            )
        length_ids = np.concatenate(
            [np.full(item["labels"].shape[0], item["length"], dtype=np.int32) for item in items]
        )
        balanced_tree_spec = (
            make_balanced_tree_spec(bucket_length)
            if "balanced" in tree_modes
            else None
        )
        sequential_tree_spec = (
            make_sequential_tree_spec(bucket_length)
            if "sequential" in tree_modes
            else None
        )
        chunk_size = chunk_size_for_bucket(bucket_length)
        for start in range(0, int(x_all.shape[0]), chunk_size):
            end = min(start + chunk_size, int(x_all.shape[0]))
            metrics = evaluate_padded_examples(
                evaluator,
                x=x_all[start:end],
                mask=mask_all[start:end],
                labels=labels_all[start:end],
                random_keys=(
                    random_keys_all[start:end]
                    if random_keys_all is not None
                    else None
                ),
                num_random_trees=num_random_trees,
                balanced_tree_spec=balanced_tree_spec,
                sequential_tree_spec=sequential_tree_spec,
                tree_modes=tree_modes,
            )
            metrics_np = {key: np.asarray(value) for key, value in metrics.items()}
            chunk_length_ids = length_ids[start:end]
            for length in sorted(set(chunk_length_ids.tolist())):
                selected = chunk_length_ids == length
                store = by_length_metrics.setdefault(int(length), {})
                for key, value in metrics_np.items():
                    store.setdefault(key, []).append(value[selected])

    return {
        str(length): aggregate_example_metrics(
            {key: jnp.asarray(np.concatenate(values)) for key, values in metrics.items()}
        )
        for length, metrics in sorted(by_length_metrics.items())
    }


def json_dumps_stable(obj: Mapping[str, Any]) -> str:
    return json.dumps(obj, indent=2, sort_keys=True) + "\n"
