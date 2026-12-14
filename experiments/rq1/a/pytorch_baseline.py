"""Shared shard training and length-range evaluation for KDA and Gated DeltaNet."""

import argparse
import json
import logging
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--task", default="tomita_7")
    parser.add_argument("--train-root", default="train_data", help="Root containing task training shard directories.")
    parser.add_argument("--eval-root", default="eval_data", help="Root containing task evaluation datasets.")
    parser.add_argument("--validate-root", help="Optional root containing task validation datasets.")
    parser.add_argument("--lr", type=float, help="Base learning rate. Defaults to 1e-4 for Dyck tasks and 1e-3 otherwise.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", default=".")
    parser.add_argument("--checkpoint-dir", help="Default: <results-dir>/<task>_<seed>_checkpoints.")
    parser.add_argument("--optimizer", choices=("amsgrad", "adamw"), default="amsgrad")
    parser.add_argument("--l2-coeff", type=float, default=0.0, help="Optional L2 penalty for AMSGrad.")
    args = parser.parse_args()
    if args.lr is None:
        args.lr = 1e-4 if args.task.startswith("d_") else 1e-3
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be positive and finite")
    if not math.isfinite(args.l2_coeff) or args.l2_coeff < 0:
        parser.error("--l2-coeff must be nonnegative and finite")
    if args.optimizer == "adamw" and args.l2_coeff:
        parser.error("--l2-coeff applies to AMSGrad; AdamW uses decoupled weight decay")
    return args


def load_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return data["input"], data["output"]


def load_training_shard(shard_dir):
    path = shard_dir / "data.npz"
    if path.is_file():
        return load_arrays(path)
    return np.load(shard_dir / "input.npy"), np.load(shard_dir / "output.npy")


def iter_batches(inputs, targets, batch_size, max_batch_tokens=None):
    """Group evaluation examples by true length and crop right padding on CPU."""
    if (
        inputs.ndim != 2 or targets.ndim != 1
        or inputs.shape[0] != targets.shape[0] or not len(targets)
    ):
        raise ValueError("Expected nonempty input [N, T] and output [N] arrays")
    if not np.issubdtype(inputs.dtype, np.integer) or not np.issubdtype(targets.dtype, np.integer):
        raise ValueError("Token IDs and class labels must be integers")

    lengths = (inputs != -1).sum(axis=1)
    if np.any(lengths == 0):
        raise ValueError("Empty sequences are not supported")

    for length in np.unique(lengths):
        length = int(length)
        rows = np.flatnonzero(lengths == length)
        size = batch_size
        if max_batch_tokens is not None:
            size = max(1, min(size, max_batch_tokens // length))
        for start in range(0, len(rows), size):
            selected = rows[start:start + size]
            batch_x = np.ascontiguousarray(inputs[selected, :length], dtype=np.int64)
            if np.any(batch_x < 0):
                raise ValueError("Only trailing -1 padding is supported")
            batch_y = np.ascontiguousarray(targets[selected], dtype=np.int64)
            yield length, batch_x, batch_y


@torch.inference_mode()
def evaluate(
    predict, eval_root, device, batch_size, max_training_length, max_batch_tokens=None,
    *, vocab_size=None, num_classes=None,
):
    files = sorted(eval_root.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No evaluation NPZ files in {eval_root}")

    stats = {}
    for path in files:
        inputs, targets = load_arrays(path)
        for length, batch_x, batch_y in iter_batches(inputs, targets, batch_size, max_batch_tokens):
            if vocab_size is not None and batch_x.max() >= vocab_size:
                raise ValueError(f"{path}: token ID exceeds the model vocabulary")
            if num_classes is not None and (batch_y.min() < 0 or batch_y.max() >= num_classes):
                raise ValueError(f"{path}: label is outside the model class range")
            x = torch.from_numpy(batch_x).to(device)
            y = torch.from_numpy(batch_y).to(device)
            try:
                logits = predict(x)
                loss = F.cross_entropy(logits.float(), y, reduction="sum").item()
                correct = (logits.argmax(dim=-1) == y).sum().item()
            except torch.cuda.OutOfMemoryError as error:
                raise RuntimeError(f"CUDA out of memory evaluating {path} at length {length}, batch {len(y)}") from error
            count = stats.setdefault(length, {"correct": 0, "count": 0, "loss": 0.0})
            count["correct"] += correct
            count["count"] += len(y)
            count["loss"] += loss

    accuracy = {
        length: counts["correct"] / counts["count"]
        for length, counts in sorted(stats.items())
    }
    in_distribution = []
    out_of_distribution = []
    if max_training_length is not None:
        in_distribution = [acc for length, acc in accuracy.items() if length <= max_training_length]
        out_of_distribution = [acc for length, acc in accuracy.items() if length > max_training_length]
    total = sum(counts["count"] for counts in stats.values())
    return {
        "num_examples": total,
        "accuracy": sum(counts["correct"] for counts in stats.values()) / total,
        "cross_entropy": sum(counts["loss"] for counts in stats.values()) / total,
        "length_accuracies": {str(length): acc for length, acc in accuracy.items()},
        "length_counts": {str(length): stats[length]["count"] for length in accuracy},
        "max_training_length": max_training_length,
        "id_accuracy": sum(in_distribution) / len(in_distribution) if in_distribution else None,
        "ood_accuracy": sum(out_of_distribution) / len(out_of_distribution) if out_of_distribution else None,
    }


@torch.no_grad()
def centralize_gradients(parameters):
    """Subtract each weight gradient's mean over all dimensions after the first."""
    for parameter in parameters:
        grad = parameter.grad
        if grad is not None and grad.ndim > 1:
            dims = tuple(range(1, grad.ndim))
            grad.sub_(grad.mean(dim=dims, keepdim=True))


class GraphTrain:
    """Capture forward, backward, and centralization with eager clipping and updates."""

    def __init__(self, model, l2_coeff):
        self.model = model
        self.l2_coeff = l2_coeff
        self.params = tuple(model.parameters())
        self.graphs = {}

    def _capture(self, batch_x, batch_y):
        device = batch_x.device
        static_x = batch_x.detach().contiguous().clone()
        static_y = batch_y.detach().contiguous().clone()

        def forward_backward():
            logits = self.model(static_x)[:, -1, :]
            cross_entropy = F.cross_entropy(logits, static_y)
            loss = cross_entropy
            if self.l2_coeff:
                penalty = sum(p.square().sum() for p in self.params if p.requires_grad)
                loss = loss + self.l2_coeff * penalty
            loss.backward()
            centralize_gradients(self.params)
            return loss, cross_entropy, logits

        with torch.cuda.device(device), torch.random.fork_rng(devices=[device.index]):
            current = torch.cuda.current_stream(device)
            warmup = torch.cuda.Stream(device=device)
            warmup.wait_stream(current)

            with torch.cuda.stream(warmup):
                for _ in range(3):
                    self.model.zero_grad(set_to_none=True)
                    forward_backward()

            current.wait_stream(warmup)
            self.model.zero_grad(set_to_none=True)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                loss, cross_entropy, logits = forward_backward()
            grads = tuple(p.grad for p in self.params)

        logging.info("Captured training CUDA graph shape=%s", tuple(batch_x.shape))
        return graph, static_x, static_y, loss.detach(), cross_entropy.detach(), logits.detach(), grads

    def __call__(self, batch_x, batch_y):
        key = tuple(batch_x.shape)
        if key not in self.graphs:
            self.graphs[key] = self._capture(batch_x, batch_y)
        graph, static_x, static_y, loss, cross_entropy, logits, grads = self.graphs[key]

        static_x.copy_(batch_x)
        static_y.copy_(batch_y)
        for param, grad in zip(self.params, grads):
            param.grad = grad
        graph.replay()
        return loss, cross_entropy, logits


def train(model_class, args, eval_batch_size):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA-enabled Flash Linear Attention environment")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda", torch.cuda.current_device())

    train_root = Path(args.train_root) / args.task
    shard_metadata = sorted(train_root.glob("*/meta.json"))
    if not shard_metadata:
        raise FileNotFoundError(f"No training shards found under {train_root}")
    metadata = [json.loads(path.read_text()) for path in shard_metadata]
    batch_size = metadata[0].get("batch_size", 256)
    if batch_size < 1 or any(meta.get("batch_size", batch_size) != batch_size for meta in metadata):
        raise ValueError(f"Training shards under {train_root} must have the same positive batch size")
    steps = sum(math.ceil(meta["shard_samples"] / batch_size) for meta in metadata)
    if not steps:
        raise ValueError(f"No training samples found under {train_root}")
    warmup_steps = max(1, int(0.2 * steps))

    results_dir = Path(args.results_dir)
    checkpoint_dir = (
        Path(args.checkpoint_dir) if args.checkpoint_dir else
        results_dir / f"{args.task}_{args.seed}_checkpoints"
    )
    eval_root = Path(args.eval_root) / args.task
    validation_root = Path(args.validate_root) / args.task if args.validate_root else None
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    inputs, targets = load_training_shard(shard_metadata[0].parent)
    model_kwargs = {
        "vocab_size": int(inputs.max()) + 1,
        "num_classes": int(targets.max()) + 1,
        "hidden_size": 64,
        "num_heads": 4,
        "head_dim": 12,
        "num_layers": 3,
    }
    model = model_class(**model_kwargs).to(device)
    amsgrad = args.optimizer == "amsgrad"
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, amsgrad=amsgrad,
        weight_decay=0.0 if amsgrad else 1e-4, fused=True,
    )
    logging.info(
        "%s parameters=%d optimizer=%s lr=%g l2=%g gradient_centralization=True",
        model_class.__name__, sum(p.numel() for p in model.parameters()),
        args.optimizer, args.lr, args.l2_coeff,
    )
    graph_train = GraphTrain(model, args.l2_coeff)
    global_step = 0
    max_training_length = 0

    def predict(inputs):
        # The original trainers used a full attention mask for unpadded evaluation batches.
        attention_mask = torch.ones_like(inputs, dtype=torch.bool)
        return model(inputs, attention_mask=attention_mask)[:, -1, :]

    for shard_index, path in enumerate(shard_metadata):
        if shard_index > 0:
            inputs, targets = load_training_shard(path.parent)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(inputs), torch.from_numpy(targets)),
            batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True,
        )
        for batch_x, batch_y in loader:
            lengths = (batch_x != -1).sum(dim=1)
            length = int(lengths[0])
            batch_x = batch_x[:, :length]
            if length == 0 or (lengths != length).any() or (batch_x < 0).any():
                raise ValueError("Training batches require nonempty sequences with shared right padding")
            max_training_length = max(length, max_training_length)
            x = batch_x.to(device=device, dtype=torch.long, non_blocking=True)
            y = batch_y.to(device=device, dtype=torch.long, non_blocking=True)
            warmup_fraction = min(1.0, (global_step + 1) / warmup_steps)
            lr = 1e-8 + warmup_fraction * (args.lr - 1e-8)
            for group in optimizer.param_groups:
                group["lr"] = lr

            loss, cross_entropy, logits = graph_train(x, y)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            global_step += 1

            if global_step % 1000 == 0:
                accuracy = (logits.argmax(dim=-1) == y).float().mean().item()
                logging.info(
                    "step=%d lr=%.3e loss=%.8f ce_loss=%.8f acc=%.4f",
                    global_step, lr, loss.item(), cross_entropy.item(), accuracy,
                )
                if validation_root is not None:
                    model.eval()
                    validation = evaluate(predict, validation_root, device, 1024, max_training_length)
                    model.train()
                    logging.info("step=%d val_loss=%.8f val_acc=%.4f",
                                 global_step, validation["cross_entropy"], validation["accuracy"])
        del inputs, targets, loader

    checkpoint_path = checkpoint_dir / "final.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_kwargs": model_kwargs,
        "args": vars(args),
        "global_step": global_step,
        "gradient_centralization": True,
        "max_training_length": max_training_length,
    }, checkpoint_path)
    logging.info("Saved final checkpoint to %s", checkpoint_path)

    del graph_train, optimizer
    model.zero_grad(set_to_none=True)
    model.eval()
    result = evaluate(predict, eval_root, device, eval_batch_size, max_training_length)
    result.update(task=args.task, seed=args.seed, gradient_centralization=True)
    for length, accuracy in result["length_accuracies"].items():
        logging.info("Length: %s - Accuracy: %.4f", length, accuracy)
    logging.info("ID accuracy (<= %d): %s", max_training_length, result["id_accuracy"])
    logging.info("OOD accuracy (> %d): %s", max_training_length, result["ood_accuracy"])

    results_dir.mkdir(parents=True, exist_ok=True)
    output = results_dir / f"{args.task}_{args.seed}.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    logging.info("Saved evaluation JSON to %s", output)
