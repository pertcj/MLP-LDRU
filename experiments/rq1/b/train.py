"""Training script for TSV datasets with train/test/val splits."""

import argparse
import functools
import logging
import os
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import chex
import jax
import haiku as hk
import haiku.data_structures as hkd
import jax.numpy as jnp
import numpy as np
import optax

from mlp_ldru.training import constants, training
import tsv_dataset
from mlp_ldru.models import positional_encodings as pos_encs_lib
import grain.python as pygrain

import orbax.checkpoint as ocp

from tensorboardX import SummaryWriter



# Suppress JAX warnings
warnings.filterwarnings("ignore", category=jnp.ComplexWarning)

# Configure logging
logging.basicConfig(
    format='%(asctime)s %(levelname)-8s %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S',
    stream=sys.stdout,
    force=True
)

# ============================================================================
# Helper Functions
# ============================================================================

def get_file_paths(data_dir: str, train_file: str) -> tuple:
    """Get paths to train/val files from base filename."""
    train_path = os.path.join(data_dir, f"{train_file}_train.tsv")
    val_path = os.path.join(data_dir, f"{train_file}_val.tsv")
    
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Training file not found: {train_path}")
    if not os.path.exists(val_path):
        raise FileNotFoundError(f"Validation file not found: {val_path}")
    
    return train_path, val_path


def get_test_file_paths(data_dir: str, test_pattern: str, test_configs: List[str]) -> Dict[tuple, str]:
    """
    Get paths to test files for each configuration.
    
    Args:
        data_dir: Directory containing test files
        test_pattern: Pattern with placeholders like "10k-{depth}-{max_args}-{length}_test.tsv"
        test_configs: List of config strings like ["3,9,50", "3,9,100", "5,10,200"]
    
    Returns:
        Dict mapping (depth, max_args, length) tuples to file paths
    """
    test_files = {}
    
    for config_str in test_configs:
        parts = config_str.split(',')
        if len(parts) != 3:
            logging.warning(f"Invalid config format '{config_str}'. Expected 'depth,max_args,length'")
            continue
        
        try:
            depth = int(parts[0].strip())
            max_args = int(parts[1].strip())
            length_range = parts[2].strip()
        except ValueError:
            logging.warning(f"Invalid config format '{config_str}'. Could not parse integers.")
            continue
        
        # Replace placeholders in pattern
        test_file = test_pattern.format(depth=depth, max_args=max_args, length=length_range)
        test_path = os.path.join(data_dir, test_file)
        
        if os.path.exists(test_path):
            test_files[(depth, max_args, length_range)] = test_path
        else:
            logging.warning(f"Test file not found: {test_path}")
    
    if not test_files:
        raise FileNotFoundError(f"No test files found matching pattern: {test_pattern}")
    
    logging.info(f"Found {len(test_files)} test files")
    for config, path in test_files.items():
        logging.info(f"  Config {config}: {path}")
    
    return test_files


def log_params_to_tb(writer, params, step, include_modules=("BinaryOperator",), log_hist=True, log_stats=True):
    """Log Haiku parameters to TensorBoard."""
    def _log_tree(prefix, tree):
        for k, v in tree.items():
            name = f"{prefix}/{k}" if prefix else k
            if isinstance(v, dict):
                _log_tree(name, v)
            else:
                name = name.replace('~/', '')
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
    # normalize; guard zeros
    nx = jnp.linalg.norm(x, axis=-1, keepdims=True)
    ny = jnp.linalg.norm(y, axis=-1, keepdims=True)
    xh = x / jnp.maximum(nx, eps)
    yh = y / jnp.maximum(ny, eps)
    sim = (xh * yh).sum(axis=-1)
    # clip to valid range to avoid tiny overshoots
    sim = jnp.clip(sim, -1.0, 1.0)
    return (1.0 - sim)**2  # cosine distance

def squared_euclidean_distance(x, y):
    diff = jnp.square(x - y).mean(axis=-1)
    return jnp.clip(diff, 0.0, 1e6)

def assoc_on_level_pairs(op_apply_pair, updates_list, updates_mask, level: int):
    """
    op_apply_pair: function (pairs: (2,E), *, depth: scalar) -> (E)
                   (or Haiku-transformed .apply partially bound to params/state)
    updates_list:  (B, L, E, A)
    updates_mask:  (B, L, 1, A)  (bool)
    """
    B, L, E, A = updates_list.shape

    # -- cache at this level (stop_grad so we only train the operator) --
    X = jax.lax.stop_gradient(updates_list[:, :, :, level])   # (B, L, E)
    M = updates_mask[:, :, 0, level]                          # (B, L) bool

    # even/odd split along sequence axis
    X_even, X_odd = X[:, 0:L:2, :], X[:, 1:L:2, :]
    M_even, M_odd = M[:, 0:L:2],   M[:, 1:L:2]

    Pe, Po = X_even.shape[1], X_odd.shape[1]
    if Pe < 2:
        return jnp.asarray(0.0, X.dtype)

    # right-pad odd to match even (so we can form triples)
    pad_k = Pe - Po                          # 0 or 1
    X_odd_p = jnp.pad(X_odd, ((0,0),(0,pad_k),(0,0)), constant_values=0.0)
    M_odd_p = jnp.pad(M_odd, ((0,0),(0,pad_k)),        constant_values=False)

    # triples (a,b,c) = (even_k, odd_k, even_{k+1})
    a, b, c = X_even[:, :-1, :], X_odd_p[:, :-1, :], X_even[:, 1:, :]   # (B,T,E)
    mask = (M_even[:, :-1] & M_odd_p[:, :-1] & M_even[:, 1:])           # (B,T) bool

    # build pairs (B,T,2,E)
    pairs_ab = jnp.stack([a, b], axis=-2)
    pairs_bc = jnp.stack([b, c], axis=-2)

    # close over depth to create a 1-arg function for vmap
    def apply_pair_onearg(pairs_2E):
        # pairs_2E: (2,E) → (E)
        return op_apply_pair(pairs_2E)

    # vectorize over (B,T)
    v_apply = jax.vmap(jax.vmap(apply_pair_onearg, in_axes=0), in_axes=0)

    # g(a,b) and g(b,c)
    ab = v_apply(pairs_ab)   # (B,T,E)
    bc = v_apply(pairs_bc)   # (B,T,E)

    # g(g(a,b), c) and g(a, g(b,c))
    left  = v_apply(jnp.stack([ab, c], axis=-2))   # (B,T,2,E) -> (B,T,E)
    right = v_apply(jnp.stack([a, bc], axis=-2))   # (B,T,2,E) -> (B,T,E)

    # distance on valid triples only
    d = _safe_cosine(left, right)                  # (B,T)
    d = jnp.where(mask, d, 0.0)

    denom = jnp.maximum(mask.sum(), 1)             # avoid div-by-zero
    return d.sum() / denom


def assoc_all_levels(op_apply_pair, updates_list, updates_mask):
    A = updates_list.shape[-1]
    losses = [assoc_on_level_pairs(op_apply_pair, updates_list, updates_mask, lvl)
              for lvl in range(0, A-1)]
    if not losses:
        return jnp.asarray(0., updates_list.dtype)
    return jnp.stack(losses).mean()

def extract_and_relabel_operator(params, module_name="BinaryOperator"):
    """
    params: Haiku params PyTree (flat mapping)
    Returns a params PyTree whose keys start with 'BinaryOperator/...'
    """
    md = hkd.to_mutable_dict(params)           # { "path/...": {"w":..., "b":...}, ... }

    # find a module path that contains 'BinaryOperator'
    candidates = [k for k in md.keys() if module_name in k]
    if not candidates:
        raise KeyError(f"No module containing '{module_name}' in params keys.")
    # choose the first (or add logic to pick a specific one)
    any_key = candidates[0]
    # the prefix up to and including 'BinaryOperator'
    cut = any_key.rfind(module_name) + len(module_name)
    prefix = any_key[:cut]                     # e.g. 'ldru_encoder/ldru/~/BinaryOperator'

    # rebuild with relabeled keys
    out = {}
    for mod_path, leaf in md.items():
        if mod_path.startswith(prefix):
            suffix = mod_path[len(prefix):].lstrip("/")   # e.g. 'linear', 'linear_1'
            new_key = f"{module_name}/{suffix}" if suffix else module_name
            out[new_key] = leaf
    return hkd.to_immutable_dict(out)

@functools.partial(
    jax.jit,
    static_argnames=(
        "model_apply_fn",
        "loss_fn",
        "accuracy_fn",
        "operator_fn",
        "ldru",
    ),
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
    l2_lambda: float = 0.0,
    assoc_weight: float = 0.0,
):
    """Compute loss and metrics for a batch."""
    all_outputs = None
    if ldru:
        # LDRU returns (logits, all_layer_outputs, all_layer_masks)
        outputs, all_outputs, all_masks = model_apply_fn(params, rng_key, batch["input"])
        operator_params = extract_and_relabel_operator(params, module_name="BinaryOperator")
        op_fn = lambda pairs: operator_fn(operator_params, pairs)
        assoc_error = assoc_all_levels(op_fn, all_outputs, all_masks)
        assoc_term = jnp.where(assoc_weight > 0.0, assoc_weight * assoc_error, 0.0)
    else:
        outputs = model_apply_fn(params, rng_key, batch["input"])
        assoc_error = jnp.asarray(0., outputs.dtype)
        assoc_term = jnp.asarray(0., outputs.dtype)

    loss, loss_metrics = loss_fn(outputs, batch["output"])
    l2_loss = 0.5 * l2_lambda * sum(jnp.sum(jnp.square(p)) for p in jax.tree_util.tree_leaves(params))
    
    loss_metrics['l2_loss'] = l2_loss
    loss_metrics['assoc_loss'] = assoc_error
    total_loss = loss + l2_loss + assoc_term

    accuracy = accuracy_fn(outputs, batch["output"]) if accuracy_fn is not None else None
    return total_loss, (loss_metrics, accuracy, outputs, all_outputs)


@functools.partial(
    jax.jit,
    static_argnames=(
        "model_apply_fn",
        "loss_fn",
        "accuracy_fn",
        "operator_fn",
        "optimizer",
        "ldru",
    ),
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
    l2_lambda: float = 0.0,
    assoc_weight: float = 0.0,
):  
    """Update parameters with gradient descent."""
    (loss, (metrics, accuracy, logits, _)), grads = jax.value_and_grad(
        _apply_loss_and_metrics_fn,
        has_aux=True)(
            params, rng_key, batch, model_apply_fn, loss_fn,
            accuracy_fn, operator_fn, ldru, l2_lambda, assoc_weight)
    
    # Gradient centralization
    def centralize_gradients(grads):
        def _centralize(g):
            if len(g.shape) > 1:
                mean = jnp.mean(g, axis=tuple(range(1, len(g.shape))), keepdims=True)
                return g - mean
            return g
        return jax.tree.map(_centralize, grads)
    
    grads = centralize_gradients(grads)
    
    # Apply updates
    updates, new_opt_state = optimizer.update(grads, opt_state, params=params)
    new_params = optax.apply_updates(params, updates)
    
    # Compute optimizer metrics
    param_norm = optax.global_norm(params)
    grad_norm = optax.global_norm(grads)
    update_norm = optax.global_norm(updates)
    
    metrics.update({
        "param_norm": param_norm,
        "grad_norm": grad_norm,
        "update_norm": update_norm,
    })
    
    return new_params, new_opt_state, (loss, metrics, accuracy, logits, grads)


def evaluate_dataset(params, eval_model, dataloader, vocab_size, rng_key, 
                     loss_fn, accuracy_fn, operator_fn, ldru, l2_lambda):
    """Evaluate model on a full dataset."""
    all_losses = []
    all_accs = []
    
    for batch_data in dataloader:
        batch = tsv_dataset.collate_batch(batch_data, vocab_size)
        loss, (_, accuracy, _, _) = _apply_loss_and_metrics_fn(
            params=params,
            rng_key=rng_key,
            batch=batch,
            model_apply_fn=eval_model.apply,
            loss_fn=loss_fn,
            accuracy_fn=accuracy_fn,
            operator_fn=operator_fn,
            ldru=ldru,
            l2_lambda=l2_lambda,
            assoc_weight=0.0  # No assoc loss in eval
        )
        all_losses.append(float(loss))
        all_accs.append(float(accuracy))
    
    return np.mean(all_losses), np.mean(all_accs)

def save_model(params, save_dir: str, step: int):
    """Save model parameters using Orbax."""
    save_path = Path(save_dir).absolute()  # Convert to absolute path
    save_path.mkdir(parents=True, exist_ok=True)
    
    checkpointer = ocp.PyTreeCheckpointer()
    checkpoint_path = save_path / f"checkpoint_{step}"
    
    checkpointer.save(
        str(checkpoint_path.absolute()),  # Ensure absolute path
        params,
        force=True  # Overwrite if exists
    )
    
    logging.info(f"Saved checkpoint to {checkpoint_path}")
    return checkpoint_path


def load_model(checkpoint_path: str, params_structure):
    """Load model parameters using Orbax."""
    checkpointer = ocp.PyTreeCheckpointer()
    checkpoint_path = Path(checkpoint_path).absolute()  # Convert to absolute path
    restored = checkpointer.restore(str(checkpoint_path), item=params_structure)
    logging.info(f"Loaded checkpoint from {checkpoint_path}")
    return restored


def main() -> None:
    # ========================================================================
    # Setup
    # ========================================================================
    parser = argparse.ArgumentParser(description='Train MLP-LDRU (and other models) on ListOps')

    # Dataset arguments
    parser.add_argument("--data_dir", required=True, type=str,
                        help="Directory containing TSV files")
    parser.add_argument("--train_file", required=True, type=str,
                        help="Training file basename (without _train.tsv suffix)")
    parser.add_argument("--test_pattern", default="10k-{depth}-{max_args}-{length}_test.tsv", type=str,
                        help="Test file pattern with placeholders: {depth}, {max_args}, {length}")
    parser.add_argument("--test_configs", 
                        type=str, 
                        nargs='+',
                        help="Test configurations as 'depth,max_args,length' (e.g., '3,9,50 3,9,100')")
    parser.add_argument("--input_cols", default=["Source"], type=str, nargs='+',
                        help="Column names for input sequences")
    parser.add_argument("--output_cols", default=["Target"], type=str, nargs='+', 
                        help="Column names for output/target sequences")
    parser.add_argument("--checkpoint_dir", default="./checkpoints", type=str,
                        help="Directory to save model checkpoints")

    # Training arguments  
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--batch_size", default=128, type=int)
    parser.add_argument("--embedding_dim", default=128, type=int)
    parser.add_argument("--num_heads", default=8, type=int)
    parser.add_argument("--num_layers", default=1, type=int)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--dropout_prob", default=0.01, type=float)
    parser.add_argument("--steps", default=200_000, type=int)
    parser.add_argument("--architecture", default="ldru", type=str)
    parser.add_argument("--l2_lambda", default=0.0, type=float)
    parser.add_argument("--log_frequency", default=500, type=int)
    parser.add_argument("--eval_frequency", default=1000, type=int)
    parser.add_argument("--optimizer", default="adam", type=str)
    parser.add_argument("--warmup_frac", default=0.2, type=float)
    parser.add_argument("--positional_encodings", default="none", type=str)
    # LDRU-specific arguments
    parser.add_argument("--operator", default="MLP", type=str, 
                        choices=constants.BINARY_OPERATORS.keys())
    parser.add_argument("--activation", choices=("relu", "silu"), default="relu",
                        help="Activation for the LDRU feed-forward layers and MLP operator.")
    parser.add_argument("--assoc_loss_weight", default=1.0, type=float,
                        help="Weight for associativity regularization loss")

    # Output arguments
    parser.add_argument("--no_tensorboard", action="store_true")
    parser.add_argument("--tensorboard_dir", default="tensorboard", type=str)
    parser.add_argument("--no_save", action="store_true")

    args = parser.parse_args()
    use_tensorboard = not args.no_tensorboard
    save = not args.no_save

    logging.info(args)
    # Get file paths
    data_path = Path(args.data_dir).absolute()
    tr_path = data_path / f"training"
    te_path = data_path / f"test"

    train_path, val_path = get_file_paths(tr_path, args.train_file)
    test_files = get_test_file_paths(te_path, args.test_pattern, args.test_configs)

    logging.info(f"Training file: {train_path}")
    logging.info(f"Validation file: {val_path}")
    logging.info(f"Test files: {test_files}")
    
    # Load training and validation datasets
    train_val_dataset = tsv_dataset.MultiFileTSVDataset(
        train_path=train_path,
        test_path=val_path,  # Use val as "test" for now
        val_path=val_path,
        input_cols=args.input_cols,
        output_cols=args.output_cols,
        max_sequence_length=None,  # Auto-detect
        delimiter='\t'
    )
    
    # Create dataloaders
    train_dataloader, _, val_dataloader = train_val_dataset.create_grain_dataloaders(args.batch_size)
    
    logging.info(f"Training samples: {len(train_val_dataset.train_dataset)}")
    logging.info(f"Validation samples: {len(train_val_dataset.val_dataset)}")
    logging.info(f"Vocabulary size: {train_val_dataset.vocab_size}")
    logging.info(f"Output size: {train_val_dataset.output_size}")
    
    # Load test datasets
    test_dataloaders = {}
    for config, test_path in test_files.items():
        depth, max_args, length = config
        test_dataset = tsv_dataset.MultiFileTSVDataset(
            train_path=train_path,  # Dummy (not used)
            test_path=test_path,
            val_path=test_path,
            input_cols=args.input_cols,
            output_cols=args.output_cols,
            max_sequence_length=None,
            delimiter='\t'
        )
        _, test_dataloader, _ = test_dataset.create_grain_dataloaders(args.batch_size)
        test_dataloaders[config] = (test_dataloader, test_dataset)
        logging.info(f"Test config (depth={depth}, max_args={max_args}, len={length}): "
                    f"{len(test_dataset.test_dataset)} samples")
    
    # ========================================================================
    # Model Setup
    # ========================================================================

    if args.positional_encodings != "none" and args.architecture not in ['transformer', 'transformer_encoder']:
        logging.warning(f"Positional encodings '{args.positional_encodings}' may not be compatible with architecture '{args.architecture}'")
        logging.warning("Please double check before proceeding.")
        exit(0)
    elif args.positional_encodings == "none":
        pos_encoding = None
        pos_encoding_params = None
    else:
        pos_encoding = pos_encs_lib.POS_ENC_TABLE.get(args.positional_encodings.upper(), None)
        pos_encoding_params = pos_encs_lib.POS_ENC_PARAMS_TABLE.get(args.positional_encodings.upper(), None)
        if pos_encoding is None:
            raise ValueError(f"Unknown positional encoding: {args.positional_encodings}")
    
    architecture_params = {
        'embedding_dim': args.embedding_dim,
        'dropout_prob': args.dropout_prob,
        'positional_encodings': pos_encoding,
        'positional_encodings_params': pos_encoding_params,
        'num_heads': args.num_heads,
        'share_weight': False,
        'use_front_rear_pos': False,
        'num_layers': None if args.num_layers == 0 else args.num_layers,
        'emb_init_scale': 0.02,
        'chunk_size': None,
        'thickness': 1,
    }
    ldru = args.architecture == "ldru"
    operator = constants.BINARY_OPERATORS[args.operator]
    
    if ldru:
        activation = {"relu": jax.nn.relu, "silu": jax.nn.silu}[args.activation]
        operator = functools.partial(operator, activation=activation)
        architecture_params['binary_operator'] = operator
        architecture_params['activation'] = activation
        architecture_params['return_embeddings'] = True

    # Create models
    if args.architecture in ['rnn', 'lstm']:
        model = constants.MODEL_BUILDERS[args.architecture](
            output_size=train_val_dataset.output_size,
            hidden_size=architecture_params['embedding_dim'])
        eval_params = architecture_params.copy()
        eval_params['dropout_prob'] = 0.0
        eval_model = constants.MODEL_BUILDERS[args.architecture](
            output_size=train_val_dataset.output_size,
            hidden_size=architecture_params['embedding_dim'])
    elif args.architecture in ['sdssm']:
        model = constants.MODEL_BUILDERS[args.architecture](
            output_size=train_val_dataset.output_size,
            state_size=architecture_params['embedding_dim'],
            num_transition_matrices=args.num_t_matrices)
        eval_params = architecture_params.copy()
        eval_params['dropout_prob'] = 0.0
        eval_model = constants.MODEL_BUILDERS[args.architecture](
            output_size=train_val_dataset.output_size,
            state_size=architecture_params['embedding_dim'],
            num_transition_matrices=args.num_t_matrices)
    else:
        model = constants.MODEL_BUILDERS[args.architecture](
            output_size=train_val_dataset.output_size,
            **architecture_params)
        eval_params = architecture_params.copy()
        eval_params['dropout_prob'] = 0.0
        eval_model = constants.MODEL_BUILDERS[args.architecture](
            output_size=train_val_dataset.output_size,
            **eval_params)
    
    model = hk.transform(model)
    eval_model = hk.transform(eval_model)
    
    # Binary operator for associativity loss
    def _op_forward(pairs):
        op = operator(args.embedding_dim)
        return op(pairs)

    binary_operator = hk.without_apply_rng(hk.transform(_op_forward))
    operator_fn = lambda params, pairs: binary_operator.apply(params, pairs)
    
    # Loss and accuracy
    def loss_fn(output, target):
        labels = target.squeeze(-1).astype(jnp.int32)
        per_item = optax.softmax_cross_entropy_with_integer_labels(output, labels)
        return per_item.mean(), {}
    
    def accuracy_fn(output: chex.Array, target: chex.Array) -> chex.Array:
        preds = jnp.argmax(output, axis=-1).astype(jnp.int32)
        labels = target.squeeze(-1).astype(jnp.int32)
        return (preds == labels).mean(dtype=jnp.float32)
    
    # ========================================================================
    # Initialize Training
    # ========================================================================
    
    rng_seq = hk.PRNGSequence(args.seed)
    
    # Initialize parameters
    dummy_iter = iter(train_dataloader)
    dummy_batch_data = next(dummy_iter)
    dummy_batch = tsv_dataset.collate_batch(dummy_batch_data, train_val_dataset.vocab_size)
    
    model_init_rng_key = jax.random.PRNGKey(args.seed)
    params = model.init(model_init_rng_key, dummy_batch["input"])

    if args.warmup_frac == 0.0:
        optimizer = training.optimizer_from_string[args.optimizer](
            learning_rate=args.lr)
    else:
        warmup_scheduler = optax.warmup_constant_schedule(
            init_value=1e-8,
            peak_value=args.lr,
            warmup_steps=int(args.steps * args.warmup_frac))
        optimizer = training.optimizer_from_string[args.optimizer](
            learning_rate=warmup_scheduler)

    optimizer = optax.chain(
        # optax.add_noise(eta=0.01, gamma=0.85, seed=training_params.seed),
        optax.clip_by_global_norm(1.0),
        # optax.add_decayed_weights(training_params.weight_decay),
        optimizer
    )
    
    opt_state = optimizer.init(params)
    
    # TensorBoard
    if use_tensorboard:
        from datetime import datetime
        timestamp = datetime.now().strftime("%d%m%y_%H%M_%f")
        exp_name = f"ListOps/{args.train_file}/{timestamp}"
        writer = SummaryWriter(log_dir=os.path.join(args.tensorboard_dir, exp_name))
        
        # Log hyperparameters
        writer.add_text('hyperparameters', str(vars(args)), 0)
    
    # ========================================================================
    # Training Loop
    # ========================================================================
    
    logging.info("Starting training...")
    step = 0
    train_iter = iter(train_dataloader)
    
    try:
        while step < args.steps:
            # Get batch
            try:
                batch_data = next(train_iter)
            except StopIteration:
                train_iter = iter(train_dataloader)
                batch_data = next(train_iter)
            
            batch = tsv_dataset.collate_batch(batch_data, train_val_dataset.vocab_size)
            
            # Update parameters
            params, opt_state, (train_loss, train_metrics, train_accuracy, _, _) = _update_parameters(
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
                l2_lambda=args.l2_lambda,
                assoc_weight=args.assoc_loss_weight,
            )
            
            step += 1
            
            # Log training metrics
            if use_tensorboard and step % 100 == 0:
                writer.add_scalar("training/loss", float(train_loss), step)
                writer.add_scalar("training/accuracy", float(train_accuracy), step)
                for key, value in train_metrics.items():
                    writer.add_scalar(f"training/{key}", float(value), step)
            
            # Evaluation
            if step % args.eval_frequency == 0 or step == args.steps:
                logging.info(f"Step {step}/{args.steps} ({100*step/args.steps:.1f}%) - "
                           f"Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.4f}")
                
                # Evaluate on validation set
                val_loss, val_accuracy = evaluate_dataset(
                    params, eval_model, val_dataloader, train_val_dataset.vocab_size,
                    next(rng_seq), loss_fn, accuracy_fn, operator_fn, ldru,
                    args.l2_lambda
                )
                
                logging.info(f"  Validation Loss: {val_loss:.4f}, Validation Acc: {val_accuracy:.4f}")
                
                if use_tensorboard:
                    writer.add_scalar("validation/loss", val_loss, step)
                    writer.add_scalar("validation/accuracy", val_accuracy, step)
                
                # Evaluate on all test sets
                for config in sorted(test_dataloaders.keys())[:1]: # just one for speed
                    depth, max_args, length = config
                    test_dataloader, test_dataset = test_dataloaders[config]
                    test_loss, test_accuracy = evaluate_dataset(
                        params, eval_model, test_dataloader, test_dataset.vocab_size,
                        next(rng_seq), loss_fn, accuracy_fn, operator_fn, ldru,
                        args.l2_lambda
                    )
                    
                    logging.info(f"  Test (d={depth}, a={max_args}, L={length}): "
                               f"Loss={test_loss:.4f}, Acc={test_accuracy:.4f}")
                    
                    if use_tensorboard:
                        config_str = f"d{depth}_a{max_args}_L{length}"
                        writer.add_scalar(f"test_{config_str}/loss", test_loss, step)
                        writer.add_scalar(f"test_{config_str}/accuracy", test_accuracy, step)
            
            # Log operator parameters
            if use_tensorboard and step % args.log_frequency == 0:
                log_params_to_tb(writer, params, step, log_hist=True, log_stats=True)
    
    except KeyboardInterrupt:
        logging.info("Training interrupted by user.")
    
    # ========================================================================
    # Final Evaluation
    # ========================================================================
    
    logging.info("\n" + "="*80)
    logging.info("Final Evaluation")
    logging.info("="*80)
    
    # Final validation
    val_loss, val_accuracy = evaluate_dataset(
        params, eval_model, val_dataloader, train_val_dataset.vocab_size,
        next(rng_seq), loss_fn, accuracy_fn, operator_fn, ldru,
        args.l2_lambda
    )
    logging.info(f"Final Validation: Loss={val_loss:.4f}, Accuracy={val_accuracy:.4f}")
    
    # Final test evaluation
    logging.info("\nTest Set Results:")
    logging.info("-" * 60)
    test_results = {}
    for config in sorted(test_dataloaders.keys()):
        depth, max_args, length = config
        test_dataloader, test_dataset = test_dataloaders[config]
        test_loss, test_accuracy = evaluate_dataset(
            params, eval_model, test_dataloader, test_dataset.vocab_size,
            next(rng_seq), loss_fn, accuracy_fn, operator_fn, ldru,
            args.l2_lambda
        )
        logging.info(f"Depth={depth}, MaxArgs={max_args}, Length={length}: "
                    f"Loss={test_loss:.4f}, Accuracy={test_accuracy:.4f}")
        
        config_key = f"depth{depth}_maxargs{max_args}_length{length}"
        test_results[config_key] = {
            "depth": depth,
            "max_args": max_args,
            "length": length,
            "loss": float(test_loss),
            "accuracy": float(test_accuracy)
        }
    
    # ========================================================================
    # Save Model
    # ========================================================================
    if save:
        checkpoint_path = save_model(
            params, 
            args.checkpoint_dir, 
            step=args.steps
        )
        
        # Save metadata as JSON
        metadata = {
            "training": {
                "completed_step": args.steps,
                "train_file": args.train_file,
                "data_dir": args.data_dir,
                "batch_size": args.batch_size,
                "learning_rate": args.lr,
                "seed": args.seed,
            },
            "model": {
                "architecture": args.architecture,
                "embedding_dim": args.embedding_dim,
                "operator": args.operator,
                "activation": args.activation if ldru else None,
                "num_heads": args.num_heads,
                "num_layers": args.num_layers,
                "dropout_prob": args.dropout_prob,
            },
            "regularization": {
                "l2_lambda": args.l2_lambda,
                "assoc_loss_weight": args.assoc_loss_weight,
            },
            "results": {
                "validation": {
                    "loss": float(val_loss),
                    "accuracy": float(val_accuracy)
                },
                "test_configs": test_results
            },
            "checkpoint_path": str(checkpoint_path)
        }
        
        metadata_path = Path(args.checkpoint_dir).absolute() / f"checkpoint_{args.steps}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logging.info("\nTraining completed successfully!")
        logging.info(f"Model saved to: {checkpoint_path}")
        logging.info(f"Metadata saved to: {metadata_path}")

    if use_tensorboard:
        writer.close()


if __name__ == '__main__':
    main()
