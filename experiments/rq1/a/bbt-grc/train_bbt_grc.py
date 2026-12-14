#!/usr/bin/env python
import os
import json
import math
import argparse
import random
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from collections import defaultdict
from pathlib import Path
import signal
import sys
import traceback
import logging

from bbt_grc import BalancedTreeCell

# Support direct execution of the experiment script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pytorch_baseline import centralize_gradients


def handle_sigterm(signum, frame):
    print("Received SIGTERM, dumping stack", file=sys.stderr, flush=True)
    traceback.print_stack(frame, file=sys.stderr)
    sys.stderr.flush()
    sys.stdout.flush()
    sys.exit(1)


signal.signal(signal.SIGTERM, handle_sigterm)

logging.basicConfig(
    format="%(asctime)s %(levelname)-8s %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%d %H:%M:%S",
)

def parse_args():
    parser = argparse.ArgumentParser(description="Train BalancedTreeCell classifier on shard dataset.")
    parser.add_argument(
        "--task",
        type=str,
        default="tomita_7",
        help="Task/dataset name. Used to locate {train_root}/{task}.",
    )
    parser.add_argument(
        "--train-root",
        type=str,
        default="train_data/",
        help="Root directory for training shards.",
    )
    parser.add_argument(
        "--eval-root",
        type=str,
        default="eval_data/",
        help="Root directory for evaluation shards.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        help="Base learning rate. Defaults to 1e-4 for Dyck tasks and 1e-3 otherwise.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed.",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=".",
        help="Directory to save evaluation JSON.",
    )
    parser.add_argument(
        "--hidden-size",
        type=int,
        default=64,
        help="Model hidden size.",
    )
    parser.add_argument(
        "--embd-dim",
        type=int,
        default=64,
        help="Token embedding dimension.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="Encoder dropout.",
    )
    parser.add_argument(
        "--in-dropout",
        type=float,
        default=0.4,
        help="Input dropout.",
    )
    parser.add_argument(
        "--out-dropout",
        type=float,
        default=0.1,
        help="Classifier dropout.",
    )
    parser.add_argument(
        "--rvnn-norm",
        type=str,
        default="layer",
        choices=["layer", "batch", "skip"],
        help="BalancedTreeCell normalization mode.",
    )
    parser.add_argument(
        "--classifier-hidden-size",
        type=int,
        default=128,
        help="Hidden size of classifier MLP when enabled.",
    )
    parser.add_argument(
        "--classifier-mlp",
        action="store_true",
        help="Use 2-layer MLP head instead of linear head.",
    )
    parser.add_argument(
        "--l2-coeff", type=float, default=0.0, help="Explicit L2 penalty coefficient."
    )
    args = parser.parse_args()
    if args.lr is None:
        args.lr = 1e-4 if args.task.startswith("d_") else 1e-3
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be positive and finite")
    if not math.isfinite(args.l2_coeff) or args.l2_coeff < 0:
        parser.error("--l2-coeff must be nonnegative and finite")
    return args

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_shard(shard_dir, only_meta=False):
    with open(os.path.join(shard_dir, "meta.json")) as f:
        meta = json.load(f)
    if only_meta:
        return None, meta

    if meta.get("compressed", False):
        npz = np.load(os.path.join(shard_dir, "data.npz"))
        arrays = {k: npz[k] for k in npz.files}
    else:
        arrays = {}
        for fname in os.listdir(shard_dir):
            if fname.endswith(".npy"):
                key = fname[:-4]
                arrays[key] = np.load(os.path.join(shard_dir, fname))

    return arrays, meta


def find_shard_dirs(train_root):
    shard_dirs = []
    for name in sorted(os.listdir(train_root)):
        path = os.path.join(train_root, name)
        if os.path.isdir(path) and os.path.exists(os.path.join(path, "meta.json")):
            shard_dirs.append(path)
    return shard_dirs


def prepare_batch(batch_x: torch.Tensor):
    """
    batch_x: [B, T_raw] with right padding value -1

    Returns:
        input_ids: [B, T]
        input_mask: [B, T] float in {0,1}
        lengths: [B]
    """
    lengths = (batch_x != -1).sum(dim=1)
    max_len = int(lengths.max().item())

    if max_len == 0:
        return None, None, None

    batch_x = batch_x[:, :max_len]
    input_mask = (batch_x != -1).float()
    input_ids = batch_x.masked_fill(batch_x == -1, 0)

    return input_ids, input_mask, lengths


# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------
class BTCClassifier(nn.Module):
    """
    Minimal classifier using bbt_grc.BalancedTreeCell, aligned to the
    classifier_framework structure you pasted, but restricted to the parts
    actually needed for this training script.

    forward(input_ids, input_mask) -> [B, C]
    """

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        hidden_size: int = 64,
        embd_dim: int = 64,
        dropout: float = 0.0,
        in_dropout: float = 0.0,
        out_dropout: float = 0.0,
        rvnn_norm: str = "layer",
        classifier_mlp: bool = False,
        classifier_hidden_size: int = 128,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.in_dropout = in_dropout
        self.out_dropout = out_dropout
        self.classifier_mlp = classifier_mlp
        self.num_classes = num_classes

        self.word_embedding = nn.Embedding(vocab_size, embd_dim, padding_idx=0)
        nn.init.normal_(self.word_embedding.weight, mean=0.0, std=0.02)
        self.transform_linear = nn.Linear(embd_dim, hidden_size)

        config = {
            "hidden_size": hidden_size,
            "dropout": dropout,
            "rvnn_norm": rvnn_norm,
        }
        self.encoder = BalancedTreeCell(config)

        if classifier_mlp:
            self.prediction_linear1 = nn.Linear(hidden_size, classifier_hidden_size)
            self.prediction_linear2 = nn.Linear(classifier_hidden_size, num_classes)
        else:
            self.prediction_linear = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, input_mask: torch.Tensor) -> torch.Tensor:
        x = self.word_embedding(input_ids)                        # [B, T, E]
        x = self.transform_linear(x)                             # [B, T, H]
        x = x * input_mask.unsqueeze(-1)                         # zero padded positions
        x = nn.functional.dropout(x, p=self.in_dropout, training=self.training)

        sequence_dict = self.encoder(x, input_mask)              # dict
        feats = sequence_dict["global_state"]                    # [B, H]

        if self.classifier_mlp:
            feats = nn.functional.dropout(feats, p=self.out_dropout, training=self.training)
            feats = nn.functional.gelu(self.prediction_linear1(feats))
            feats = nn.functional.dropout(feats, p=self.out_dropout, training=self.training)
            logits = self.prediction_linear2(feats)
        else:
            logits = self.prediction_linear(feats)

        return logits


# ---------------------------------------------------------------------
# Eval
# ---------------------------------------------------------------------
@torch.no_grad()
def evaluate_length_ranges(
    model,
    eval_root: str,
    batch_size: int = 256,
    device: torch.device | None = None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    model.eval()

    length_to_hits = defaultdict(list)

    for fname in sorted(os.listdir(eval_root)):
        if not fname.endswith(".npz"):
            continue

        path = os.path.join(eval_root, fname)
        data = np.load(path)

        x = torch.from_numpy(data["input"]).long()
        y = torch.from_numpy(data["output"]).long()

        ds = TensorDataset(x, y)
        dl = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=4,
        )

        for batch_x, batch_y in dl:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            input_ids, input_mask, lengths = prepare_batch(batch_x)
            if input_ids is None:
                continue

            input_ids = input_ids.to(device)
            input_mask = input_mask.to(device)
            lengths = lengths.to(device)

            logits = model(input_ids, input_mask)                # [B, C]
            preds = logits.argmax(dim=-1)                        # [B]
            correct = (preds == batch_y)                         # [B]

            logging.info(
                f"Eval batch: max length {int(lengths.max().item())}, "
                f"accuracy {correct.float().mean().item():.4f}"
            )

            for seq_len, is_correct in zip(lengths.tolist(), correct.tolist()):
                length_to_hits[int(seq_len)].append(int(is_correct))

    length_to_acc = {
        L: (sum(hits) / len(hits))
        for L, hits in length_to_hits.items()
        if len(hits) > 0
    }

    return length_to_hits, length_to_acc


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------
def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    task = args.task
    train_root = f"{args.train_root}/{task}"
    eval_root = f"{args.eval_root}/{task}"

    shard_dirs = find_shard_dirs(train_root)
    assert len(shard_dirs) > 0, f"No shards found under {train_root}"

    arrays0, _ = load_shard(shard_dirs[0])
    x0 = torch.from_numpy(arrays0["input"]).long()
    y0 = torch.from_numpy(arrays0["output"]).long()

    vocab_size = int(x0[x0 >= 0].max().item()) + 1
    num_classes = int(y0.max().item()) + 1

    batch_size = 256

    total_steps = 0
    for shard_dir in shard_dirs:
        _, meta = load_shard(shard_dir, only_meta=True)
        N = meta["shard_samples"]
        total_steps += math.ceil(N / batch_size)

    warmup_steps = max(1, int(0.2 * total_steps))
    base_lr = args.lr
    lr_start = 1e-8

    model = BTCClassifier(
        vocab_size=vocab_size,
        num_classes=num_classes,
        hidden_size=args.hidden_size,
        embd_dim=args.embd_dim,
        dropout=args.dropout,
        in_dropout=args.in_dropout,
        out_dropout=args.out_dropout,
        rvnn_norm=args.rvnn_norm,
        classifier_mlp=args.classifier_mlp,
        classifier_hidden_size=args.classifier_hidden_size,
    ).to(device)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"total parameters: {total}")
    logging.info(f"trainable parameters: {trainable}")
    logging.info("optimizer=amsgrad lr=%g l2=%g hidden_size=%d gradient_centralization=True",
                 args.lr, args.l2_coeff, args.hidden_size)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        amsgrad=True,
        weight_decay=0.0,
    )
    criterion = nn.CrossEntropyLoss()

    global_step = 0
    max_training_length = 0
    log_interval = 1000

    model.train()

    for shard_idx, shard_dir in enumerate(shard_dirs):
        arrays, meta = load_shard(shard_dir)

        x = torch.from_numpy(arrays["input"]).long()
        y = torch.from_numpy(arrays["output"]).long()

        dataset = TensorDataset(x, y)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=4,
            pin_memory=True,
        )

        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            input_ids, input_mask, lengths = prepare_batch(batch_x)
            if input_ids is None:
                continue

            input_ids = input_ids.to(device)
            input_mask = input_mask.to(device)
            lengths = lengths.to(device)

            max_training_length = max(max_training_length, int(lengths.max().item()))

            if global_step < warmup_steps:
                t = float(global_step + 1) / float(warmup_steps)
                curr_lr = lr_start + t * (base_lr - lr_start)
            else:
                curr_lr = base_lr

            for pg in optimizer.param_groups:
                pg["lr"] = curr_lr

            logits = model(input_ids, input_mask)                # [B, C]
            ce_loss = criterion(logits, batch_y.long())

            with torch.no_grad():
                preds = logits.argmax(dim=-1)
                acc = (preds == batch_y.long()).float().mean().item()

            loss = ce_loss
            if args.l2_coeff:
                l2 = sum(p.square().sum() for p in model.parameters() if p.requires_grad)
                loss = ce_loss + args.l2_coeff * l2

            optimizer.zero_grad()
            loss.backward()
            centralize_gradients(model.parameters())
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            global_step += 1

            if global_step % log_interval == 0:
                logging.info(
                    f"step={global_step} "
                    f"lr={curr_lr:.3e} "
                    f"loss={loss.item():.4f} "
                    f"ce_loss={ce_loss.item():.4f} "
                    f"acc={acc:.4f}"
                )

        del arrays, meta

    model.eval()
    _, results = evaluate_length_ranges(
        model,
        eval_root=eval_root,
        batch_size=64,
        device=device,
    )

    sorted_lengths = sorted(results.keys())
    id_vals = [results[L] for L in sorted_lengths if L <= max_training_length]
    ood_vals = [results[L] for L in sorted_lengths if L > max_training_length]

    id_acc = float(np.mean(id_vals)) if len(id_vals) > 0 else float("nan")
    ood_acc = float(np.mean(ood_vals)) if len(ood_vals) > 0 else float("nan")

    for length_key in sorted_lengths:
        logging.info(f"Length: {length_key} - Accuracy: {results[length_key]:.4f}")

    logging.info(f"ID accuracy (<= {max_training_length}): {id_acc:.4f}")
    logging.info(f"OOD accuracy (> {max_training_length}): {ood_acc:.4f}")

    output = {
        "task": task,
        "seed": args.seed,
        "gradient_centralization": True,
        "length_accuracies": {str(L): float(acc) for L, acc in results.items()},
        "id_accuracy": float(id_acc),
        "ood_accuracy": float(ood_acc),
        "max_training_length": int(max_training_length),
        "model": "BalancedTreeCell",
        "hidden_size": int(args.hidden_size),
        "embd_dim": int(args.embd_dim),
        "dropout": float(args.dropout),
        "in_dropout": float(args.in_dropout),
        "out_dropout": float(args.out_dropout),
        "rvnn_norm": args.rvnn_norm,
        "classifier_mlp": bool(args.classifier_mlp),
        "classifier_hidden_size": int(args.classifier_hidden_size),
    }

    os.makedirs(args.results_dir, exist_ok=True)
    out_name = os.path.join(args.results_dir, f"{task}_{args.seed}.json")
    with open(out_name, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Saved evaluation JSON to {out_name}")


if __name__ == "__main__":
    main()
