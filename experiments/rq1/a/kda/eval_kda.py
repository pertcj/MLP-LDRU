#!/usr/bin/env python3
"""Evaluate KDA checkpoints on unpadded length buckets with chunk attention."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from train_kda import KDAClassifier
from pytorch_baseline import evaluate


def force_chunk_kda(model):
    """Use chunk kernels even when FLA's eval dispatch would override .mode.

    FLA selects fused_recurrent for short sequences when attention.training is
    False. KDA has no dropout or batch normalization, so its training flag can
    select the chunk path while the surrounding evaluator stays in inference
    mode. Only attention modules and their children receive this flag.
    """
    for block in model.backbone.layers:
        block.attn.mode = "chunk"
        block.attn.train(True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="tomita_7")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", type=Path, default=Path("."))
    parser.add_argument(
        "--checkpoint-dir", type=Path,
        help="Default: <results-dir>/<task>_<seed>_checkpoints",
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        help="Default: <checkpoint-dir>/final.pt",
    )
    parser.add_argument(
        "--eval-root", type=Path,
        help="Task directory containing evaluation NPZ files; inferred from task by default.",
    )
    parser.add_argument("--output", type=Path, help="Default: <results-dir>/<task>_<seed>.json")
    parser.add_argument("--device", default="cuda", help="CUDA device, e.g. cuda:0")
    parser.add_argument("--batch-size", type=int, default=64, help="Maximum examples per batch")
    parser.add_argument(
        "--max-batch-tokens", type=int,
        help="Optional token cap; disabled by default. One sequence is the minimum batch.",
    )
    parser.add_argument(
        "--max-training-length", type=int,
        help="Longest training sequence, required for ID/OOD summaries if absent from checkpoint.",
    )
    args = parser.parse_args(argv)
    for name in ("batch_size", "max_batch_tokens", "max_training_length"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.checkpoint is None:
        checkpoint_dir = args.checkpoint_dir or (
            args.results_dir / f"{args.task}_{args.seed}_checkpoints"
        )
        args.checkpoint = checkpoint_dir / "final.pt"
    return args


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Run this script in your CUDA-enabled FLA environment")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)

    # The saved optimizer state stays on the CPU and is discarded before inference.
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model_kwargs = dict(checkpoint["model_kwargs"])
    saved_args = checkpoint.get("args", {})
    task = saved_args.get("task", args.task)
    seed = saved_args.get("seed", args.seed)
    global_step = checkpoint.get("global_step")
    gradient_centralization = checkpoint.get("gradient_centralization")
    max_training_length = args.max_training_length
    if max_training_length is None:
        max_training_length = checkpoint.get("max_training_length")
    state_dict = checkpoint["model_state_dict"]
    del checkpoint

    eval_root = args.eval_root
    if eval_root is None:
        if not task:
            raise ValueError("Checkpoint has no saved task; supply --eval-root")
        eval_root = Path(saved_args.get("eval_root", "eval_data")) / task

    model = KDAClassifier(**model_kwargs)
    model.load_state_dict(state_dict, strict=True)
    del state_dict
    model.requires_grad_(False).eval().to(device)
    force_chunk_kda(model)
    logging.info("Loaded %s: model_kwargs=%s", args.checkpoint, model_kwargs)
    logging.info("KDA execution: chunk kernels at every length; autograd disabled")
    if max_training_length is None:
        logging.info("ID/OOD summaries omitted: supply --max-training-length (not saved by training)")
    torch.cuda.reset_peak_memory_stats(device)

    def predict(inputs):
        return model(inputs, last_token_only=True)

    result = evaluate(
        predict, eval_root, device, args.batch_size, max_training_length, args.max_batch_tokens,
        vocab_size=model_kwargs["vocab_size"], num_classes=model_kwargs["num_classes"],
    )
    result.update({
        "checkpoint": str(args.checkpoint.resolve()),
        "eval_root": str(eval_root.resolve()),
        "task": task,
        "seed": seed,
        "global_step": global_step,
        "gradient_centralization": gradient_centralization,
        "model_kwargs": model_kwargs,
        "expand_v": 2.0,
        "batch_size": args.batch_size,
        "max_batch_tokens": args.max_batch_tokens,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
    })
    for length, accuracy in result["length_accuracies"].items():
        logging.info("Length %s: accuracy=%.6f n=%d", length, accuracy, result["length_counts"][length])
    logging.info("Overall accuracy=%.6f cross_entropy=%.6f",
                 result["accuracy"], result["cross_entropy"])
    if max_training_length is not None:
        logging.info("Mean per-length accuracy: ID=%s OOD=%s",
                     result["id_accuracy"], result["ood_accuracy"])

    output = args.output or args.results_dir / f"{task}_{seed}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    logging.info("Saved %s", output)


if __name__ == "__main__":
    main()
