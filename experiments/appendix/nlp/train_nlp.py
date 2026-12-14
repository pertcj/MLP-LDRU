"""Train MLP-LDRU and Transformer baselines on HuggingFace NLP datasets."""

import argparse
import functools
import logging
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import chex
import jax
import haiku as hk
import haiku.data_structures as hkd
import jax.numpy as jnp
import jax.nn as jnn
import numpy as np
import optax

warnings.filterwarnings("ignore", category=jnp.ComplexWarning)

logging.basicConfig(
    format="%(asctime)s %(levelname)-8s %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout,
    force=True,
)

SCRIPT_DIR = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(
    description="Train MLP-LDRU and Transformer encoder models on HF NLP datasets"
)

# Hugging Face dataset args
parser.add_argument("--hf_dataset", type=str, required=True,
                    help="HF dataset name (e.g. 'ag_news', 'dbpedia_14', 'nyu-mll/glue')")
parser.add_argument("--hf_subset", type=str, default=None,
                    help="HF subset/config for multi-task datasets (e.g. 'mrpc', 'sst2', 'mnli')")
parser.add_argument("--hf_config", type=str, default=None,
                    help="Kept for backward compat; for GLUE prefer --hf_subset.")
parser.add_argument("--hf_train_split", type=str, default=None,
                    help="Train split name; if None and GLUE, will be inferred.")
parser.add_argument("--hf_val_split", type=str, default=None,
                    help="Val split name; if None and GLUE, will be inferred.")
parser.add_argument("--hf_test_split", type=str, default=None,
                    help="Test split name; if None and GLUE, will be inferred.")
parser.add_argument("--hf_text_col", type=str, default=None,
                    help="Primary text column. Preset automatically for GLUE, ag_news, and dbpedia_14.")
parser.add_argument("--hf_text_pair_col", type=str, default=None,
                    help="Secondary text column for pair tasks. Preset automatically for supported GLUE tasks.")
parser.add_argument("--hf_label_col", type=str, default="label",
                    help="Label column")
parser.add_argument("--hf_tokenizer_name", type=str, default="bert-base-uncased",
                    help="HuggingFace tokenizer name")
parser.add_argument("--hf_val_fraction", type=float, default=0.1,
                    help="If no validation split exists, take this fraction from train")
parser.add_argument("--hf_max_length", type=int, default=256,
                    help="Truncate/pad sequences to this length")
parser.add_argument("--hf_lowercase", action="store_true",
                    help="Lowercase text before tokenization")
parser.add_argument("--hf_min_freq", type=int, default=1,
                    help="Min token frequency to keep in vocab")

# Checkpoint / logging
parser.add_argument("--checkpoint_dir", default=str(SCRIPT_DIR / "checkpoints"), type=str,
                    help="Directory to save model checkpoints")

# Training arguments
parser.add_argument("--seed", default=0, type=int)
parser.add_argument("--batch_size", default=32, type=int)
parser.add_argument("--embedding_dim", default=128, type=int)
parser.add_argument("--num_heads", default=8, type=int)
parser.add_argument("--num_layers", default=1, type=int)
parser.add_argument("--lr", default=2e-5, type=float)
parser.add_argument("--dropout_prob", default=0.01, type=float)
parser.add_argument("--steps", default=100_000, type=int)
parser.add_argument("--architecture", default="ldru", choices=("ldru", "transformer_encoder"), type=str)
parser.add_argument("--l2_lambda", default=0.0, type=float)
parser.add_argument("--log_frequency", default=500, type=int)
parser.add_argument("--eval_frequency", default=1000, type=int)
parser.add_argument("--optimizer", default="adam", type=str)
parser.add_argument("--warmup_frac", default=0.2, type=float)
parser.add_argument("--positional_encodings", default="none", type=str)

# Model-specific arguments
parser.add_argument("--operator", default="MLP", type=str,
                    choices=("MLP", "GRC", "elementwise_sum", "linear", "gated_sum"))
parser.add_argument("--assoc_loss_weight", default=0.1, type=float)
parser.add_argument("--weight_decay", default=1e-5, type=float)

# Output arguments
parser.add_argument("--use_tensorboard", action="store_true",
                    help="Enable TensorBoard logging")
parser.add_argument("--tensorboard_dir", default=str(SCRIPT_DIR / "tensorboard"), type=str,
                    help="TensorBoard output directory")
parser.add_argument("--no_save", action="store_true",
                    help="Skip checkpoint and metadata writing")

args = parser.parse_args()

def infer_glue_splits(dataset: str, subset: str | None,
                      train_split: str | None,
                      val_split: str | None,
                      test_split: str | None) -> tuple[str, str, str]:
    """Infer split names for GLUE if not set"""
    dataset_key = dataset.lower()
    if not dataset_key.endswith("glue"):
        # fall back to user or defaults
        return (
            train_split or "train",
            val_split or "validation",
            test_split or "test",
        )
    # GLUE
    subset = (subset or "sst2").lower()
    if subset == "mnli":
        t = train_split or "train"
        v = val_split or "validation_matched"
        te = test_split or "test_matched"
        return t, v, te
    # all others: train/validation/test
    return (
        train_split or "train",
        val_split or "validation",
        test_split or "test",
    )

def hf_config_for_dataset(dataset: str, subset: str | None, config: str | None) -> str | None:
    if config is not None:
        return config
    if not dataset.lower().endswith("glue"):
        return subset
    return (subset or "sst2").lower()


_DATASET_PRESETS = {
    "ag_news": ("text", None),
    "dbpedia_14": ("content", None),
}

_GLUE_TEXT_PRESETS = {
    "sst2": ("sentence", None),
    "cola": ("sentence", None),
    "mrpc": ("sentence1", "sentence2"),
    "qqp": ("question1", "question2"),
    "qnli": ("question", "sentence"),
    "mnli": ("premise", "hypothesis"),
}


def is_mnli(parsed_args: argparse.Namespace) -> bool:
    return (
        parsed_args.hf_dataset.lower().endswith("glue")
        and (parsed_args.hf_subset or parsed_args.hf_config or "").lower() == "mnli"
    )


def apply_dataset_preset(parsed_args: argparse.Namespace) -> None:
    dataset = parsed_args.hf_dataset.lower()
    preset = None

    if dataset.endswith("glue"):
        subset = (parsed_args.hf_subset or parsed_args.hf_config or "sst2").lower()
        preset = _GLUE_TEXT_PRESETS.get(subset)
    else:
        preset = _DATASET_PRESETS.get(dataset)

    if preset is not None:
        text_col, text_pair_col = preset
        if parsed_args.hf_text_col is None:
            parsed_args.hf_text_col = text_col
        if parsed_args.hf_text_pair_col is None:
            parsed_args.hf_text_pair_col = text_pair_col

    if parsed_args.hf_text_col is None:
        raise ValueError(
            "No text-column preset exists for this dataset. Pass --hf_text_col "
            "and optionally --hf_text_pair_col explicitly."
        )


def matthews_corrcoef(y_true, y_pred):
    y_true = jnp.asarray(y_true, dtype=jnp.int32).ravel()
    y_pred = jnp.asarray(y_pred, dtype=jnp.int32).ravel()

    tp = jnp.sum((y_true == 1) & (y_pred == 1))
    tn = jnp.sum((y_true == 0) & (y_pred == 0))
    fp = jnp.sum((y_true == 0) & (y_pred == 1))
    fn = jnp.sum((y_true == 1) & (y_pred == 0))

    # cast ONCE here
    tp = tp.astype(jnp.float32)
    tn = tn.astype(jnp.float32)
    fp = fp.astype(jnp.float32)
    fn = fn.astype(jnp.float32)

    tpfp = tp + fp
    tpfn = tp + fn
    tnfp = tn + fp
    tnfn = tn + fn

    den = jnp.sqrt(tpfp * tpfn * tnfp * tnfn)
    den = jnp.maximum(den, 1e-12)

    num = tp * tn - fp * fn
    mcc = num / den
    # mcc = jnp.clip(mcc, -1.0, 1.0)
    return float(mcc)

def log_params_to_tb(writer, params, step, include_modules=("BinaryOperator",), log_hist=True, log_stats=True):
    def _log_tree(prefix, tree):
        for k, v in tree.items():
            name = f"{prefix}/{k}" if prefix else k
            if isinstance(v, dict):
                _log_tree(name, v)
            else:
                name = name.replace("~/", "")
                if not any(mod in name for mod in include_modules):
                    continue
                arr = jnp.asarray(v)
                if log_stats:
                    writer.add_scalar(f"{name}_mean", float(arr.mean()), step)
                    writer.add_scalar(f"{name}_std", float(arr.std()), step)
                if log_hist:
                    writer.add_histogram(name, arr, step)
    _log_tree("", params)


def _safe_cosine(x, y, eps=1e-8):
    nx = jnp.linalg.norm(x, axis=-1, keepdims=True)
    ny = jnp.linalg.norm(y, axis=-1, keepdims=True)
    xh = x / jnp.maximum(nx, eps)
    yh = y / jnp.maximum(ny, eps)
    sim = (xh * yh).sum(axis=-1)
    sim = jnp.clip(sim, -1.0, 1.0)
    return (1.0 - sim) ** 2


def assoc_on_level_pairs(op_apply_pair, updates_list, updates_mask, level: int):
    B, L, E, A = updates_list.shape
    X = jax.lax.stop_gradient(updates_list[:, :, :, level])
    M = updates_mask[:, :, 0, level]

    X_even, X_odd = X[:, 0:L:2, :], X[:, 1:L:2, :]
    M_even, M_odd = M[:, 0:L:2],   M[:, 1:L:2]

    Pe, Po = X_even.shape[1], X_odd.shape[1]
    if Pe < 2:
        return jnp.asarray(0.0, X.dtype)

    pad_k = Pe - Po
    X_odd_p = jnp.pad(X_odd, ((0,0),(0,pad_k),(0,0)), constant_values=0.0)
    M_odd_p = jnp.pad(M_odd, ((0,0),(0,pad_k)),        constant_values=False)

    a, b, c = X_even[:, :-1, :], X_odd_p[:, :-1, :], X_even[:, 1:, :]
    mask = (M_even[:, :-1] & M_odd_p[:, :-1] & M_even[:, 1:])

    pairs_ab = jnp.stack([a, b], axis=-2)
    pairs_bc = jnp.stack([b, c], axis=-2)

    depth = jnp.asarray(level, dtype=X.dtype)

    def apply_pair_onearg(pairs_2E):
        return op_apply_pair(pairs_2E, depth=depth)

    v_apply = jax.vmap(jax.vmap(apply_pair_onearg, in_axes=0), in_axes=0)

    ab = v_apply(pairs_ab)
    bc = v_apply(pairs_bc)

    left  = v_apply(jnp.stack([ab, c], axis=-2))
    right = v_apply(jnp.stack([a, bc], axis=-2))

    d = _safe_cosine(left, right)
    d = jnp.where(mask, d, 0.0)

    denom = jnp.maximum(mask.sum(), 1)
    return d.sum() / denom


def assoc_all_levels(op_apply_pair, updates_list, updates_mask):
    A = updates_list.shape[-1]
    losses = [assoc_on_level_pairs(op_apply_pair, updates_list, updates_mask, lvl)
              for lvl in range(0, A-1)]
    if not losses:
        return jnp.asarray(0., updates_list.dtype)
    return jnp.stack(losses).mean()


def extract_and_relabel_operator(params, module_name="BinaryOperator"):
    md = hkd.to_mutable_dict(params)
    candidates = [k for k in md.keys() if module_name in k]
    if not candidates:
        raise KeyError(f"No module containing '{module_name}' in params keys.")
    any_key = candidates[0]
    cut = any_key.rfind(module_name) + len(module_name)
    prefix = any_key[:cut]

    out = {}
    for mod_path, leaf in md.items():
        if mod_path.startswith(prefix):
            suffix = mod_path[len(prefix):].lstrip("/")
            new_key = f"{module_name}/{suffix}" if suffix else module_name
            out[new_key] = leaf
    return hkd.to_immutable_dict(out)


@functools.partial(
    jax.jit,
    static_argnames=("model_apply_fn","loss_fn","accuracy_fn","operator_fn","ldru"),
)
def _apply_loss_and_metrics_fn(
    params: hk.Params,
    rng_key: chex.PRNGKey,
    batch,
    model_apply_fn,
    loss_fn,
    accuracy_fn,
    operator_fn,
    ldru: bool = False,
    pad_id=None,
    l2_lambda: float = 0.0,
    assoc_weight: float = 0.0,
):
    all_outputs = None
    if ldru:
        outputs, all_outputs, all_masks = model_apply_fn(params, rng_key, batch["input"], pad_id=pad_id)
        operator_params = extract_and_relabel_operator(params, module_name="BinaryOperator")
        op_fn = lambda pairs, depth: operator_fn(operator_params, pairs, depth=depth)
        assoc_error = assoc_all_levels(op_fn, all_outputs, all_masks)
        assoc_term = assoc_weight * assoc_error
    else:
        outputs = model_apply_fn(params, rng_key, batch["input"])
        assoc_error = jnp.asarray(0., outputs.dtype)
        assoc_term = jnp.asarray(0., outputs.dtype)

    loss, loss_metrics = loss_fn(outputs, batch["output"])
    l2_loss = 0.5 * l2_lambda * sum(jnp.sum(jnp.square(p)) for p in jax.tree_util.tree_leaves(params))

    loss_metrics["l2_loss"] = l2_loss
    loss_metrics["assoc_loss"] = assoc_error

    total_loss = loss + l2_loss + assoc_term
    accuracy, macro_f1 = (accuracy_fn(outputs, batch["output"]) if accuracy_fn is not None else (None, None))
    return total_loss, (loss_metrics, accuracy, macro_f1, outputs, all_outputs)


@functools.partial(
    jax.jit,
    static_argnames=("model_apply_fn","loss_fn","accuracy_fn","operator_fn","optimizer","ldru"),
)
def _update_parameters(
    params: hk.Params,
    rng_key: chex.PRNGKey,
    batch,
    model_apply_fn,
    loss_fn,
    accuracy_fn,
    operator_fn,
    optimizer: optax.GradientTransformation,
    opt_state: optax.OptState,
    ldru: bool=False,
    pad_id=None,
    l2_lambda: float = 0.0,
    assoc_weight: float = 0.0,
):
    (loss, (metrics, accuracy, macro_f1, logits, _)), grads = jax.value_and_grad(
        _apply_loss_and_metrics_fn, has_aux=True)(
            params, rng_key, batch, model_apply_fn, loss_fn,
            accuracy_fn, operator_fn, ldru, pad_id, l2_lambda, assoc_weight)

    def centralize_gradients(grads):
        def _centralize(g):
            if len(g.shape) > 1:
                mean = jnp.mean(g, axis=tuple(range(1, len(g.shape))), keepdims=True)
                return g - mean
            return g
        return jax.tree.map(_centralize, grads)

    grads = centralize_gradients(grads)
    updates, new_opt_state = optimizer.update(grads, opt_state, params=params)
    new_params = optax.apply_updates(params, updates)

    param_norm = optax.global_norm(params)
    grad_norm = optax.global_norm(grads)
    update_norm = optax.global_norm(updates)

    metrics.update({
        "param_norm": param_norm,
        "grad_norm": grad_norm,
        "update_norm": update_norm,
    })

    return new_params, new_opt_state, (loss, metrics, accuracy, macro_f1, logits, grads)


def evaluate_dataset(
    params,
    eval_model,
    dataloader,
    vocab_size,
    rng_key,
    loss_fn,
    accuracy_fn,
    operator_fn,
    ldru,
    pad_id,
    l2_lambda,
    collate_batch_fn,
    return_mcc: bool = False,
):
    all_losses, all_accs, all_macro_f1s = [], [], []

    if return_mcc:
        all_true, all_pred = [], []

    for batch_data in dataloader:
        batch = collate_batch_fn(batch_data, vocab_size, pad_id)

        loss, (_, accuracy, macro_f1, logits, _) = _apply_loss_and_metrics_fn(
            params=params,
            rng_key=rng_key,
            batch=batch,
            model_apply_fn=eval_model.apply,
            loss_fn=loss_fn,
            accuracy_fn=accuracy_fn,
            operator_fn=operator_fn,
            ldru=ldru,
            pad_id=pad_id,
            l2_lambda=l2_lambda,
            assoc_weight=0.0,
        )
        all_losses.append(float(loss))
        if accuracy is not None:
            all_accs.append(float(accuracy))
        if macro_f1 is not None:
            all_macro_f1s.append(float(macro_f1))

        if return_mcc:
            preds = np.asarray(jnp.argmax(logits, axis=-1))
            true = np.asarray(batch["output"].squeeze(-1))
            all_pred.append(preds)
            all_true.append(true)

    mean_loss = float(np.mean(all_losses))
    mean_acc = float(np.mean(all_accs)) if all_accs else None
    mean_f1 = float(np.mean(all_macro_f1s)) if all_macro_f1s else None

    if return_mcc:
        y_true = np.concatenate(all_true, axis=0)
        y_pred = np.concatenate(all_pred, axis=0)
        mcc = matthews_corrcoef(y_true, y_pred)
        return mean_loss, mean_acc, mcc

    return mean_loss, mean_acc, mean_f1


def save_model(params, save_dir: str, step: int):
    import orbax.checkpoint as ocp

    save_path = Path(save_dir).absolute()
    save_path.mkdir(parents=True, exist_ok=True)
    checkpointer = ocp.PyTreeCheckpointer()
    checkpoint_path = save_path / f"checkpoint_{step}"
    checkpointer.save(str(checkpoint_path.absolute()), params, force=True)
    logging.info(f"Saved checkpoint to {checkpoint_path}")
    return checkpoint_path


def load_model(checkpoint_path: str, params_structure):
    import orbax.checkpoint as ocp

    checkpointer = ocp.PyTreeCheckpointer()
    checkpoint_path = Path(checkpoint_path).absolute()
    restored = checkpointer.restore(str(checkpoint_path), item=params_structure)
    logging.info(f"Loaded checkpoint from {checkpoint_path}")
    return restored


def main() -> None:
    apply_dataset_preset(args)
    logging.info(args)

    from mlp_ldru.training import constants, training
    from mlp_ldru.training.training import log_dataclass_hparams
    from mlp_ldru.models import positional_encodings as pos_encs_lib

    try:
        from hf_handlers import (
            make_hf_classification_bundle,
            collate_batch as hf_collate_batch,
        )
    except ImportError as exc:
        raise ImportError(
            "NLP experiments require the `nlp` extra. Install it with "
            "`python -m pip install -e '.[nlp]'`."
        ) from exc

    # ========================================================================
    # Dataset setup (HuggingFace)
    # ========================================================================
    logging.info(f"Loading HuggingFace dataset: {args.hf_dataset}"
                 + (f'/{args.hf_subset}' if args.hf_subset else ""))

    # GLUE split inference
    train_split, val_split, test_split = infer_glue_splits(
        args.hf_dataset, args.hf_subset, args.hf_train_split, args.hf_val_split, args.hf_test_split
    )

    # reuse bundle factory; it must accept pair col
    bundle = make_hf_classification_bundle(
        name=args.hf_dataset,
        config=hf_config_for_dataset(args.hf_dataset, args.hf_subset, args.hf_config),
        text_col=args.hf_text_col,
        text_pair_col=args.hf_text_pair_col,
        label_col=args.hf_label_col,
        train_split=train_split,
        val_split=val_split,
        test_split=test_split,
        val_fraction=args.hf_val_fraction,
        batch_size=args.batch_size,
        lowercase=args.hf_lowercase,
        min_freq=args.hf_min_freq,
        max_len=args.hf_max_length,
        tokenizer_name=args.hf_tokenizer_name,
        seed=args.seed,
    )

    train_dataloader, val_dataloader, test_dataloader = bundle.create_dataloaders(args.batch_size)
    mnli_mismatched_bundle = None
    mnli_mismatched_val_dataloader = None
    mnli_mismatched_test_dataloader = None

    if is_mnli(args):
        logging.info("Loading MNLI mismatched evaluation splits.")
        mnli_mismatched_bundle = make_hf_classification_bundle(
            name=args.hf_dataset,
            config="mnli",
            text_col=args.hf_text_col,
            text_pair_col=args.hf_text_pair_col,
            label_col=args.hf_label_col,
            train_split=train_split,
            val_split="validation_mismatched",
            test_split="test_mismatched",
            val_fraction=args.hf_val_fraction,
            batch_size=args.batch_size,
            lowercase=args.hf_lowercase,
            min_freq=args.hf_min_freq,
            max_len=args.hf_max_length,
            tokenizer_name=args.hf_tokenizer_name,
            seed=args.seed,
        )
        _, mnli_mismatched_val_dataloader, mnli_mismatched_test_dataloader = (
            mnli_mismatched_bundle.create_dataloaders(args.batch_size)
        )

    collate_batch_fn = lambda batch_data, vs, pad: hf_collate_batch(
        batch_data, vs, pad, tokenizer=bundle.tokenizer, max_len=bundle.max_len
    )

    print(f"Train size: {len(bundle._train_ds)}")
    print(f"Validation size: {len(bundle._val_ds)}")
    print(f"Test size: {len(bundle._test_ds)}")
    if mnli_mismatched_bundle is not None:
        print(f"MNLI mismatched validation size: {len(mnli_mismatched_bundle._val_ds)}")
        print(f"MNLI mismatched test size: {len(mnli_mismatched_bundle._test_ds)}")

    logging.info(f"Vocabulary size: {bundle.vocab_size}")
    logging.info(f"Output size (num classes): {bundle.output_size}")


    if args.positional_encodings != "none" and args.architecture != "transformer_encoder":
        logging.warning(
            f"Positional encodings '{args.positional_encodings}' may not be compatible "
            f"with architecture '{args.architecture}'")
        sys.exit(0)
    elif args.positional_encodings == "none":
        pos_encoding = None
        pos_encoding_params = None
    else:
        pos_encoding = pos_encs_lib.POS_ENC_TABLE.get(args.positional_encodings.upper(), None)
        pos_encoding_params = pos_encs_lib.POS_ENC_PARAMS_TABLE.get(args.positional_encodings.upper(), None)
        if pos_encoding is None:
            raise ValueError(f"Unknown positional encoding: {args.positional_encodings}")

    architecture_params = {
        "embedding_dim": args.embedding_dim,
        "dropout_prob": args.dropout_prob,
        "positional_encodings": pos_encoding,
        "positional_encodings_params": pos_encoding_params,
        "num_heads": args.num_heads,
        "share_weight": False,
        "use_front_rear_pos": False,
        "num_layers": None if args.num_layers == 0 else args.num_layers,
        "emb_init_scale": 0.02,
        "chunk_size": None,
        "thickness": 1,
    }
    ldru = False
    architecture_params["vocab_size"] = bundle.vocab_size

    if args.architecture == "ldru":
        architecture_params["binary_operator"] = constants.BINARY_OPERATORS[args.operator]
        architecture_params["return_embeddings"] = True
        ldru = True

    model = constants.MODEL_BUILDERS[args.architecture](
        output_size=bundle.output_size,
        **architecture_params)
    eval_params = architecture_params.copy()
    eval_params["dropout_prob"] = 0.0
    eval_model = constants.MODEL_BUILDERS[args.architecture](
        output_size=bundle.output_size,
        **eval_params)

    model = hk.transform(model)
    eval_model = hk.transform(eval_model)

    # Binary operator for associativity loss
    def _op_forward(pairs, depth):
        op = constants.BINARY_OPERATORS[args.operator](args.embedding_dim)
        return op(pairs, depth=depth)

    binary_operator = hk.without_apply_rng(hk.transform(_op_forward))
    operator_fn = lambda params, pairs, depth: binary_operator.apply(params, pairs, depth=depth)

    return_mcc = (args.hf_subset or args.hf_config or "").lower() in ("cola",)
    logging_metric = "mcc" if return_mcc else "macro_f1"

    def loss_fn(output, target):
        labels = target.squeeze(-1).astype(jnp.int32)
        per_item = optax.softmax_cross_entropy_with_integer_labels(output, labels)
        return per_item.mean(), {}

    def accuracy_fn(output: chex.Array, target: chex.Array):
        preds = jnp.argmax(output, axis=-1).astype(jnp.int32)
        true  = target.squeeze(-1).astype(jnp.int32)
        mask  = (true >= 0)

        correct = (preds == true) & mask
        accuracy = correct.sum(dtype=jnp.float32) / jnp.maximum(mask.sum(dtype=jnp.float32), 1.0)

        C = output.shape[-1]
        true_oh = jnn.one_hot(jnp.clip(true, 0, C-1), C, dtype=jnp.float32) * mask[:, None]
        pred_oh = jnn.one_hot(jnp.clip(preds, 0, C-1), C, dtype=jnp.float32) * mask[:, None]

        TP = (true_oh * pred_oh).sum(axis=0)
        FP = pred_oh.sum(axis=0) - TP
        FN = true_oh.sum(axis=0) - TP

        eps = 1e-8
        precision = TP / (TP + FP + eps)
        recall    = TP / (TP + FN + eps)
        f1_per_c  = 2 * precision * recall / (precision + recall + eps)
        macro_f1  = f1_per_c.mean().astype(jnp.float32)
        return accuracy.astype(jnp.float32), macro_f1

    rng_seq = hk.PRNGSequence(args.seed)

    dummy_iter = iter(train_dataloader)
    dummy_batch_data = next(dummy_iter)
    dummy_batch = collate_batch_fn(dummy_batch_data, bundle.vocab_size, bundle.pad_id)

    model_init_rng_key = jax.random.PRNGKey(args.seed)
    params = model.init(model_init_rng_key, dummy_batch["input"])

    if args.warmup_frac == 0.0:
        optimizer = training.optimizer_from_string[args.optimizer](learning_rate=args.lr)
    else:
        warmup_scheduler = optax.warmup_constant_schedule(
            init_value=1e-8,
            peak_value=args.lr,
            warmup_steps=int(args.steps * args.warmup_frac),
        )
        optimizer = training.optimizer_from_string[args.optimizer](
            learning_rate=warmup_scheduler
        )

    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.add_decayed_weights(args.weight_decay),
        optimizer,
    )
    opt_state = optimizer.init(params)

    # TensorBoard
    if args.use_tensorboard:
        from tensorboardX import SummaryWriter
        from datetime import datetime

        timestamp = datetime.now().strftime("%d%m%y_%H%M_%f")
        exp_name = f"{args.hf_dataset}{('/' + (args.hf_subset or args.hf_config)) if (args.hf_subset or args.hf_config) else ''}/{timestamp}"
        writer = SummaryWriter(log_dir=str(Path(args.tensorboard_dir) / exp_name))
        log_dataclass_hparams(writer, vars(args))

    logging.info("Starting training...")
    step = 0
    train_iter = iter(train_dataloader)

    try:
        while step < args.steps:
            try:
                batch_data = next(train_iter)
            except StopIteration:
                train_iter = iter(train_dataloader)
                batch_data = next(train_iter)

            batch = collate_batch_fn(batch_data, bundle.vocab_size, bundle.pad_id)

            params, opt_state, (train_loss, train_metrics, train_accuracy, train_macro_f1, _, _) = _update_parameters(
                params=params,
                rng_key=next(rng_seq),
                batch=batch,
                model_apply_fn=model.apply,
                loss_fn=loss_fn,
                accuracy_fn=accuracy_fn,
                operator_fn=operator_fn,
                optimizer=optimizer,
                opt_state=opt_state,
                ldru=ldru,
                pad_id=bundle.pad_id,
                l2_lambda=args.l2_lambda,
                assoc_weight=args.assoc_loss_weight,
            )

            step += 1

            if args.use_tensorboard and step % 100 == 0:
                writer.add_scalar("training/loss", float(train_loss), step)
                if train_accuracy is not None:
                    writer.add_scalar("training/accuracy", float(train_accuracy), step)
                if train_macro_f1 is not None:
                    writer.add_scalar("training/macro_f1", float(train_macro_f1), step)
                for key, value in train_metrics.items():
                    writer.add_scalar(f"metrics/{key}", float(value), step)

            if step % args.eval_frequency == 0 or step == args.steps:
                logging.info(
                    f"Step {step}/{args.steps} ({100*step/args.steps:.1f}%) - "
                    f"Train Loss: {train_loss:.4f}, "
                    f"Train Acc: {train_accuracy if train_accuracy is not None else float('nan'):.4f}, "
                    f"Train Macro F1: {train_macro_f1 if train_macro_f1 is not None else float('nan'):.4f}"
                )

                val_loss, val_accuracy, val_macro_f1 = evaluate_dataset(
                    params, eval_model, val_dataloader, bundle.vocab_size,
                    next(rng_seq), loss_fn, accuracy_fn, operator_fn, ldru, bundle.pad_id,
                    args.l2_lambda, collate_batch_fn, return_mcc=return_mcc
                )

                logging.info(
                    f"  Validation Loss: {val_loss:.4f}, "
                    f"Validation Acc: {val_accuracy if val_accuracy is not None else float('nan'):.4f}, "
                    f"Validation {logging_metric}: {val_macro_f1 if val_macro_f1 is not None else float('nan'):.4f}"
                )

                if args.use_tensorboard:
                    writer.add_scalar("validation/loss", val_loss, step)
                    if val_accuracy is not None:
                        writer.add_scalar("validation/accuracy", val_accuracy, step)
                    if val_macro_f1 is not None:
                        writer.add_scalar(f"validation/{logging_metric}", val_macro_f1, step)

            if args.use_tensorboard and step % args.log_frequency == 0:
                log_params_to_tb(writer, params, step, log_hist=True, log_stats=True)

    except KeyboardInterrupt:
        logging.info("Training interrupted by user.")

    
    logging.info("=" * 80)
    logging.info("Final Evaluation")
    logging.info("=" * 80)

    val_loss, val_accuracy, val_macro_f1 = evaluate_dataset(
        params, eval_model, val_dataloader, bundle.vocab_size,
        next(rng_seq), loss_fn, accuracy_fn, operator_fn, ldru, bundle.pad_id,
        args.l2_lambda, collate_batch_fn, return_mcc=return_mcc
    )
    logging.info(
        f"Final Validation: Loss={val_loss:.4f}, "
        f"Accuracy={(val_accuracy if val_accuracy is not None else float('nan')):.4f}, "
        f"{logging_metric.capitalize()}={(val_macro_f1 if val_macro_f1 is not None else float('nan')):.4f}"
    )

    logging.info("Test Set Results:")
    logging.info("-" * 60)
    test_loss, test_accuracy, test_macro_f1 = evaluate_dataset(
        params, eval_model, test_dataloader, bundle.vocab_size,
        next(rng_seq), loss_fn, accuracy_fn, operator_fn, ldru, bundle.pad_id,
        args.l2_lambda, collate_batch_fn, return_mcc=return_mcc
    )
    logging.info(
        f"Test: Loss={test_loss:.4f}, "
        f"Accuracy={(test_accuracy if test_accuracy is not None else float('nan')):.4f}, "
        f"{logging_metric.capitalize()}={(test_macro_f1 if test_macro_f1 is not None else float('nan')):.4f}"
    )

    def result_dict(loss, accuracy, metric):
        return {
            "loss": float(loss),
            "accuracy": float(accuracy) if accuracy is not None else None,
            logging_metric: float(metric) if metric is not None else None,
        }

    results_metadata = {
        "validation": result_dict(val_loss, val_accuracy, val_macro_f1),
        "test": result_dict(test_loss, test_accuracy, test_macro_f1),
    }

    if mnli_mismatched_bundle is not None:
        logging.info("MNLI Mismatched Validation Results:")
        logging.info("-" * 60)
        mm_val_loss, mm_val_accuracy, mm_val_macro_f1 = evaluate_dataset(
            params, eval_model, mnli_mismatched_val_dataloader, bundle.vocab_size,
            next(rng_seq), loss_fn, accuracy_fn, operator_fn, ldru, bundle.pad_id,
            args.l2_lambda, collate_batch_fn, return_mcc=return_mcc
        )
        logging.info(
            f"Validation Mismatched: Loss={mm_val_loss:.4f}, "
            f"Accuracy={(mm_val_accuracy if mm_val_accuracy is not None else float('nan')):.4f}, "
            f"{logging_metric.capitalize()}={(mm_val_macro_f1 if mm_val_macro_f1 is not None else float('nan')):.4f}"
        )

        logging.info("MNLI Mismatched Test Results:")
        logging.info("-" * 60)
        mm_test_loss, mm_test_accuracy, mm_test_macro_f1 = evaluate_dataset(
            params, eval_model, mnli_mismatched_test_dataloader, bundle.vocab_size,
            next(rng_seq), loss_fn, accuracy_fn, operator_fn, ldru, bundle.pad_id,
            args.l2_lambda, collate_batch_fn, return_mcc=return_mcc
        )
        logging.info(
            f"Test Mismatched: Loss={mm_test_loss:.4f}, "
            f"Accuracy={(mm_test_accuracy if mm_test_accuracy is not None else float('nan')):.4f}, "
            f"{logging_metric.capitalize()}={(mm_test_macro_f1 if mm_test_macro_f1 is not None else float('nan')):.4f}"
        )

        results_metadata = {
            "validation_matched": result_dict(val_loss, val_accuracy, val_macro_f1),
            "test_matched": result_dict(test_loss, test_accuracy, test_macro_f1),
            "validation_mismatched": result_dict(mm_val_loss, mm_val_accuracy, mm_val_macro_f1),
            "test_mismatched": result_dict(mm_test_loss, mm_test_accuracy, mm_test_macro_f1),
        }

    logging.info("Training completed successfully!")
    if args.no_save:
        logging.info("Skipping checkpoint and metadata writing because --no_save was set.")
    else:
        checkpoint_path = save_model(params, args.checkpoint_dir, step=args.steps)

        metadata = {
            "training": {
                "completed_step": args.steps,
                "hf_dataset": args.hf_dataset,
                "hf_subset": args.hf_subset,
                "batch_size": args.batch_size,
                "learning_rate": args.lr,
                "seed": args.seed,
            },
            "model": {
                "architecture": args.architecture,
                "embedding_dim": args.embedding_dim,
                "operator": args.operator,
                "num_heads": args.num_heads,
                "num_layers": args.num_layers,
                "dropout_prob": args.dropout_prob,
            },
            "regularization": {
                "l2_lambda": args.l2_lambda,
                "assoc_loss_weight": args.assoc_loss_weight,
                "weight_decay": args.weight_decay,
            },
            "results": results_metadata,
            "checkpoint_path": str(checkpoint_path),
            "vocab_size": bundle.vocab_size,
            "num_classes": bundle.output_size,
            "pad_id": bundle.pad_id,
            "max_len": bundle.max_len,
        }

        metadata_path = Path(args.checkpoint_dir).absolute() / f"checkpoint_{args.steps}_metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logging.info(f"Model saved to: {checkpoint_path}")
        logging.info(f"Metadata saved to: {metadata_path}")

    if args.use_tensorboard:
        writer.close()


if __name__ == "__main__":
    main()
