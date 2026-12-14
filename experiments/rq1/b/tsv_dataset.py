"""CSV/TSV dataset loader with Grain support for efficient data loading.
Aligned to ListOps tokenization:
  - Preprocess: ']' -> 'X', remove '(' and ')'
  - Whitespace tokenization
  - Special tokens: <PAD>=0, <UNK>=1, <CLS>=2
  - Vocab built from validation split (first ~1000 rows), sorted for stability
  - <CLS> is prepended to every input sequence
"""

import csv
import os
from typing import Dict, List, Optional, Any, Set, Tuple

import numpy as np
import jax.numpy as jnp
import jax.nn as jnn
import chex
import grain.python as pygrain

import re

from mlp_ldru.tasks import task as task_lib

import math
import random
from collections import Counter, defaultdict
from typing import Iterable, Tuple, Dict, Any, List

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
CLS_TOKEN = "<CLS>"
BEGIN_TOKEN = "<BEGIN>"

PAD_ID = 0
UNK_ID = 1
CLS_ID = 2
BEGIN_ID = 3

class TextEncoder:
    def __init__(self, vocab_tokens: List[str]):
        """
        vocab_tokens: tokens discovered from data (excluding specials).
        We inject specials in front with fixed IDs:
           0:<PAD>, 1:<UNK>, 2:<CLS>, 3:<BEGIN>
        """
        core_tokens = sorted(set(vocab_tokens) - {PAD_TOKEN, UNK_TOKEN, CLS_TOKEN, BEGIN_TOKEN})
        self.vocab_tokens = [PAD_TOKEN, UNK_TOKEN, CLS_TOKEN, BEGIN_TOKEN] + core_tokens
        self.token_to_id = {tok: i for i, tok in enumerate(self.vocab_tokens)}
        self.id_to_token = {i: tok for i, tok in enumerate(self.vocab_tokens)}
        self.vocab_size = len(self.vocab_tokens)
        self.pad_id = PAD_ID

    @staticmethod
    def _whitespace_tokenize(text: str) -> List[str]:
        return text.split()

    def encode(self, text: str, add_cls: bool = True, add_begin: bool = False) -> List[int]:
        tokens = self._whitespace_tokenize(text)
        ids = [self.token_to_id.get(tok, UNK_ID) for tok in tokens]
        ids = ids[:]
        if add_cls:
            ids = ids + [CLS_ID]
        if add_begin:
            ids = [BEGIN_ID] + ids
        return ids

    def decode(self, token_ids: List[int]) -> str:
        return " ".join(self.id_to_token.get(i, UNK_TOKEN) for i in token_ids)

class TSVDataset:
    """Grain-compatible dataset for TSV/CSV files, ListOps-style tokenization."""

    def __init__(self,
                 csv_path: str,
                 input_cols: List[str],
                 output_cols: List[str],
                 max_sequence_length: Optional[int] = None,
                 encoder: Optional[TextEncoder] = None,
                 output_size: Optional[int] = None,
                 delimiter: str = '\t'):
        """
        Args:
            csv_path: Path to TSV/CSV file
            input_cols: Column names for input sequences (e.g., ["Source"])
            output_cols: Column names for outputs (e.g., ["Target"])
            max_sequence_length: Maximum sequence length after adding <CLS>
                                If None, will auto-detect from data
            encoder: Text encoder for tokenization (required for inputs)
            output_size: Output vocabulary size (max target id + 1), informational
            delimiter: TSV/CSV delimiter (default '\t')
        """
        self.csv_path = csv_path
        self.input_cols = input_cols
        self.output_cols = output_cols
        self.encoder = encoder
        self.output_size = output_size
        self.delimiter = delimiter

        self.data = self._load_data()
        
        # Auto-detect max_sequence_length if not provided
        if max_sequence_length is None:
            self.max_sequence_length = self._detect_max_sequence_length()
        else:
            self.max_sequence_length = max_sequence_length

    def _load_data(self) -> List[Dict[str, str]]:
        data = []
        with open(self.csv_path, 'r', newline='') as f:
            reader = csv.DictReader(f, delimiter=self.delimiter)
            for row in reader:
                data.append(row)
        return data

    def _detect_max_sequence_length(self) -> int:
        """
        Auto-detect the maximum sequence length from the data.
        Scans all input sequences and returns the maximum length.
        """
        if self.encoder is None:
            raise ValueError("Encoder must be provided to auto-detect max sequence length")
        
        max_len = 0
        for row in self.data:
            for col in self.input_cols:
                if col in row and row[col] is not None:
                    text = self._preprocess_text(str(row[col]))
                    ids = self.encoder.encode(text, add_cls=True)
                    max_len = max(max_len, len(ids))
        
        if max_len == 0:
            raise ValueError("Could not detect max sequence length - no valid input data found")
        
        return max_len

    @staticmethod
    def _preprocess_text(text: str) -> str:
        """
        Apply the same fix as the original ListOps pipeline:
          - Replace ']' with 'X'
          - Remove '(' and ')'
        """
        text = text.replace(']', 'X')
        text = text.replace('(', '')
        text = text.replace(')', '')
        return text

    def _parse_input(self, value: str) -> List[int]:
        assert self.encoder is not None, "Encoder must be provided for inputs."
        text = self._preprocess_text(str(value))
        ids = self.encoder.encode(text, add_cls=True)  # prepend <CLS>
        
        if len(ids) > 1 and self.max_sequence_length is not None:
            # Truncate to max length (keeping <CLS>)
            max_input_len = self.max_sequence_length  # account for <CLS>
            if len(ids) > max_input_len:
                # print("Truncating input from", len(ids), "to", max_input_len)
                ids = ids[:max_input_len]
            elif len(ids) < max_input_len:
                # print("Padding input from", len(ids), "to", max_input_len)
                ids = ids + [PAD_ID] * (max_input_len - len(ids))
        return ids

    @staticmethod
    def _parse_output(value: str) -> List[int]:
        # ListOps Target is a single integer.
        s = str(value).strip()
        if ',' in s:
            return [int(x.strip()) for x in s.split(',')]
        return [int(s)]

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        row = self.data[index]

        # Inputs: concatenate selected columns in order
        input_ids: List[int] = []
        for col in self.input_cols:
            if col in row and row[col] is not None:
                input_ids.extend(self._parse_input(row[col]))

        # Outputs
        output_ids: List[int] = []
        for col in self.output_cols:
            if col in row and row[col] is not None:
                output_ids.extend(self._parse_output(row[col]))

        return {
            'input': np.array(input_ids, dtype=np.int32),
            'output': np.array(output_ids, dtype=np.int32),
        }


class MultiFileTSVDataset:
    """Multi-file dataset manager with shared vocabulary built from validation."""

    def __init__(self,
                 train_path: str,
                 test_path: str,
                 val_path: str,
                 input_cols: List[str],
                 output_cols: List[str],
                 max_sequence_length: Optional[int] = None,
                 delimiter: str = '\t',
                 vocab_from_val_limit: int = 1001 
                 ):
        self.train_path = train_path
        self.test_path = test_path
        self.val_path = val_path
        self.input_cols = input_cols
        self.output_cols = output_cols
        self.max_sequence_length = max_sequence_length
        self.delimiter = delimiter
        self.vocab_from_val_limit = vocab_from_val_limit

        self.encoder = self._build_val_vocab_encoder()
        self.vocab_size = self.encoder.vocab_size

        # Determine output size across all splits
        self.output_size = self._determine_output_size()

        # Create datasets
        self.train_dataset = TSVDataset(
            train_path, input_cols, output_cols, max_sequence_length,
            self.encoder, self.output_size, delimiter)
        self.test_dataset = TSVDataset(
            test_path, input_cols, output_cols, max_sequence_length,
            self.encoder, self.output_size, delimiter)
        self.val_dataset = TSVDataset(
            val_path, input_cols, output_cols, max_sequence_length,
            self.encoder, self.output_size, delimiter)

    @staticmethod
    def _preprocess_text(text: str) -> str:
        return text.replace(']', 'X').replace('(', '').replace(')', '')

    def _build_val_vocab_encoder(self) -> TextEncoder:
        """Build vocabulary from validation file, first ~1000 rows, whitespace tokens."""
        vocab_set: Set[str] = set()

        if os.path.exists(self.val_path):
            with open(self.val_path, 'r', newline='') as f:
                reader = csv.DictReader(f, delimiter=self.delimiter)
                count = 0
                for row in reader:
                    for col in self.input_cols:
                        if col in row and row[col] is not None:
                            text = self._preprocess_text(str(row[col]))
                            vocab_set.update(text.split())
                    count += 1
                    if self.vocab_from_val_limit is not None and count >= self.vocab_from_val_limit:
                        break

        return TextEncoder(list(vocab_set))

    def _determine_output_size(self) -> int:
        """Determine output vocabulary size (max label + 1) from all files."""
        all_values: Set[int] = set()

        for path in [self.train_path, self.test_path, self.val_path]:
            if os.path.exists(path):
                with open(path, 'r', newline='') as f:
                    reader = csv.DictReader(f, delimiter=self.delimiter)
                    for row in reader:
                        for col in self.output_cols:
                            if col in row and row[col] is not None:
                                s = str(row[col]).strip()
                                items = s.split(',') if ',' in s else [s]
                                for it in items:
                                    it = it.strip()
                                    if it:
                                        try:
                                            all_values.add(int(it))
                                        except ValueError:
                                            pass

        return (max(all_values) + 1) if all_values else 2

    def create_grain_dataloaders(self, batch_size: int, seed: int = 42):
        """Create Grain DataLoaders for train/test/val datasets."""
        # Training dataset with shuffling
        train_dataset = (
            pygrain.MapDataset.source(self.train_dataset)
            .seed(seed)
            .shuffle()
            .batch(batch_size=batch_size)
            .repeat()
        )

        # Test dataset (no shuffling)
        test_dataset = (
            pygrain.MapDataset.source(self.test_dataset)
            .batch(batch_size=512)
        )

        # Validation dataset (no shuffling)
        val_dataset = (
            pygrain.MapDataset.source(self.val_dataset)
            .batch(batch_size=512)
        )

        return train_dataset, test_dataset, val_dataset

def collate_batch(batch: List[Dict[str, np.ndarray]], vocab_size: int) -> Dict[str, jnp.ndarray]:
    """Collate batch for JAX training."""
    # Extract inputs and outputs
    inputs = batch["input"]
    outputs = batch["output"]

    # Pad to same length within batch
    max_input_len = max(len(inp) for inp in inputs)
    max_output_len = max(len(out) for out in outputs)

    # Pad sequences
    padded_inputs = []
    padded_outputs = []

    for inp, out in zip(inputs, outputs):
        # Pad input
        if len(inp) < max_input_len:
            print("Padding input from", len(inp), "to", max_input_len)
            padded_inp = np.concatenate([inp, np.zeros(max_input_len - len(inp), dtype=np.int32)])
        else:
            padded_inp = inp
            # print("Truncating input from", len(inp), "to", max_input_len)
            # padded_inp = inp[:max_input_len]
        padded_inputs.append(padded_inp)

    # Convert to JAX arrays
    inputs_array = jnp.array(padded_inputs)
    outputs_array = jnp.array(outputs)

    # One-hot encode inputs
    inputs_onehot = jnn.one_hot(inputs_array, vocab_size, dtype=jnp.float32)

    return {
        "input": inputs_onehot,
        "output": outputs_array
    }


# -----------------
# Task wrapper
# -----------------
class TSVTask(task_lib.GeneralizationTask):
    """Task wrapper for TSV datasets."""

    def __init__(self, vocab_size: int, output_size: int):
        self._vocab_size = vocab_size
        self._output_size = output_size

    @property
    def input_size(self) -> int:
        # Size of one-hot dimension expected by current collate_batch
        return self._vocab_size

    @property
    def output_size(self) -> int:
        return self._output_size

    def sample_batch(self, rng_key: chex.PRNGKey,
                     length: int, batch_size: int) -> task_lib.Batch:
        """This method is not used with Grain DataLoader."""
        raise NotImplementedError("Use Grain DataLoader instead")

    def output_length(self, input_length: int) -> int:
        """Return output length for given input length."""
        return input_length

    def pointwise_loss_fn(self, output: chex.Array, target: chex.Array) -> chex.Array:
        pass

    def accuracy_fn(self, logits: chex.Array, targets: chex.Array) -> chex.Array:
        """Compute pointwise accuracy."""
        predictions = jnp.argmax(logits, axis=-1)
        return (predictions == targets).astype(jnp.float32)

    def accuracy_mask(self, target: chex.Array) -> chex.Array:
        """Return mask for accuracy computation."""
        return jnp.ones(target.shape[:-1])


# =========================
# Analysis / Inspection API
# =========================

def _parse_output_field(value: str) -> List[int]:
    """Parse output field (kept in sync with TSVDataset._parse_output)."""
    s = str(value).strip()
    if ',' in s:
        return [int(x.strip()) for x in s.split(',')]
    return [int(s)]


def compute_label_distribution(multi_ds: MultiFileTSVDataset) -> Dict[int, int]:
    """
    Count labels in the training file directly from its rows to avoid any
    batching/padding effects.
    Assumes single-label classification (first int in 'output' list).
    """
    counts = Counter()
    for row in multi_ds.train_dataset.data:
        for col in multi_ds.output_cols:
            if col in row and row[col] is not None:
                vals = _parse_output_field(row[col])
                if len(vals) > 0:
                    counts[vals[0]] += 1
    return dict(counts)


def label_stats(multi_ds: MultiFileTSVDataset) -> Dict[str, Any]:
    """
    Return a rich stats dict about labels in the training split.
    Includes: counts, proportions, entropy, num_classes, total_examples.
    """
    counts = compute_label_distribution(multi_ds)
    total = sum(counts.values())
    if total == 0:
        return {
            "total_examples": 0,
            "num_classes": 0,
            "counts": {},
            "proportions": {},
            "entropy_bits": 0.0,
        }

    props = {k: v / total for k, v in counts.items()}
    entropy = -sum(p * math.log(p, 2) for p in props.values())
    return {
        "total_examples": total,
        "num_classes": len(counts),
        "counts": dict(sorted(counts.items(), key=lambda kv: kv[0])),
        "proportions": dict(sorted(props.items(), key=lambda kv: kv[0])),
        "entropy_bits": entropy,
    }


def compute_label_distribution_per_operator(multi_ds: MultiFileTSVDataset) -> dict[int, dict[int, int]]:

    """
    Count label frequencies for each operator separately.
    Works for rows like:
        {"Source": "( ( [SM 2 ) 3 ) ]", "Target": "5"}
    Returns: {op_token_str: {label_id: count}}
    """
    counts = defaultdict(Counter)

    # regex to extract the first [OP token from Source
    op_re = re.compile(r"\[([A-Z]+)")

    for row in multi_ds.train_dataset.data:
        src = row.get("Source", "")
        tgt = row.get("Target", "")

        # extract operator like "[SM"
        m = op_re.search(src)
        if not m:
            op = "<UNK>"
        else:
            op = f"[{m.group(1)}"   # e.g. "[SM", "[MED", "[MAX"

        try:
            label = int(tgt.strip())
        except Exception:
            continue  # skip if Target can't be parsed as int

        counts[op][label] += 1

    return {op: dict(lbls) for op, lbls in counts.items()}

def label_stats_per_operator(multi_ds: MultiFileTSVDataset):
    """
    Compute per-operator label stats (counts, proportions, entropy).
    """
    op_counts = compute_label_distribution_per_operator(multi_ds)
    stats = {}

    for op, lbl_counts in op_counts.items():  # <-- op is already like '[MIN'
        total = sum(lbl_counts.values())
        if total == 0:
            continue

        props = {k: v / total for k, v in lbl_counts.items()}
        entropy = -sum(p * math.log(p, 2) for p in props.values())

        stats[op] = {
            "total_examples": total,
            "num_classes": len(lbl_counts),
            "counts": dict(sorted(lbl_counts.items())),
            "proportions": dict(sorted(props.items())),
            "entropy_bits": entropy,
        }

    return stats


def _strip_specials(tokens: List[str]) -> List[str]:
    """Remove <PAD>, <UNK>, <CLS> tokens for cleaner display."""
    specials = {PAD_TOKEN, UNK_TOKEN, CLS_TOKEN}
    return [t for t in tokens if t not in specials]


def decode_input_ids(ids: Iterable[int], encoder: TextEncoder, remove_specials: bool = True) -> str:
    """Decode a sequence of ids into a space-separated string."""
    tokens = [encoder.id_to_token.get(i, UNK_TOKEN) for i in ids]
    if remove_specials:
        tokens = _strip_specials(tokens)
    return " ".join(tokens)


def sequence_length_stats_on_train(multi_ds: MultiFileTSVDataset) -> Dict[str, Any]:
    """
    Compute length stats (after tokenization) on the training dataset.
    Includes CLS in the count because that’s what the model will see.
    """
    lengths = []
    for idx in range(len(multi_ds.train_dataset)):
        ex = multi_ds.train_dataset[idx]
        lengths.append(int(ex["input"].shape[0]))

    if not lengths:
        return {
            "count": 0, "min": 0, "max": 0, "mean": 0.0, "p50": 0, "p90": 0, "p95": 0
        }

    arr = np.array(lengths)
    return {
        "count": int(arr.size),
        "min": int(arr.min()),
        "max": int(arr.max()),
        "mean": float(arr.mean()),
        "p50": int(np.percentile(arr, 50)),
        "p90": int(np.percentile(arr, 90)),
        "p95": int(np.percentile(arr, 95)),
    }


def build_index_by_label(multi_ds: MultiFileTSVDataset) -> Dict[int, List[int]]:
    """
    Build an index: label -> list of dataset indices (into train split).
    """
    label_to_indices = defaultdict(list)
    for i in range(len(multi_ds.train_dataset)):
        item = multi_ds.train_dataset[i]
        # Assume first element of 'output' is the class id
        label = int(item["output"][0]) if item["output"].size > 0 else -1
        label_to_indices[label].append(i)
    return dict(label_to_indices)


def print_label_summary(multi_ds: MultiFileTSVDataset) -> None:
    """
    Pretty-prints label diversity information for the training split.
    """
    stats = label_stats(multi_ds)
    print("=== Label Diversity (Training) ===")
    print(f"Total examples : {stats['total_examples']}")
    print(f"Num classes    : {stats['num_classes']}")
    print(f"Entropy (bits) : {stats['entropy_bits']:.4f}")
    print("\nCounts per label:")
    for lbl, cnt in stats["counts"].items():
        prop = stats["proportions"][lbl]
        print(f"  Label {lbl:>3}: {cnt:>6}  ({prop*100:6.2f}%)")
    print()

    length_stats = sequence_length_stats_on_train(multi_ds)
    print("=== Tokenized Lengths (Training) ===")
    print(
        f"Count={length_stats['count']}, "
        f"min={length_stats['min']}, p50={length_stats['p50']}, "
        f"p90={length_stats['p90']}, p95={length_stats['p95']}, max={length_stats['max']}, "
        f"mean={length_stats['mean']:.2f}"
    )
    print()


def print_examples_per_label(
    multi_ds: MultiFileTSVDataset,
    per_label: int = 3,
    seed: int = 0,
    remove_specials: bool = True,
) -> None:
    """
    Print up to `per_label` decoded examples for each label from the training split.

    Args:
        per_label: number of examples to print per label
        seed: RNG seed for reproducible sampling
        remove_specials: if True, omit <PAD>/<UNK>/<CLS> from printed text
    """
    rng = random.Random(seed)
    label_to_indices = build_index_by_label(multi_ds)

    print("=== Examples per label (Training) ===")
    for label, indices in sorted(label_to_indices.items(), key=lambda kv: kv[0]):
        if not indices:
            continue
        pick = indices if len(indices) <= per_label else rng.sample(indices, per_label)
        print(f"\n--- Label {label} (showing {len(pick)} of {len(indices)} examples) ---")
        for i, idx in enumerate(pick, 1):
            item = multi_ds.train_dataset[idx]
            decoded = decode_input_ids(item["input"], multi_ds.encoder, remove_specials=remove_specials)
            print(f"[{i}] idx={idx}  len={len(item['input'])}  ->  {decoded}")


def print_random_examples(
    multi_ds: MultiFileTSVDataset,
    k: int = 5,
    seed: int = 0,
    remove_specials: bool = True,
) -> None:
    """
    Print `k` random training examples with their label.
    """
    rng = random.Random(seed)
    n = len(multi_ds.train_dataset)
    if n == 0:
        print("No training examples available.")
        return
    picks = rng.sample(range(n), k if k < n else n)
    print(f"=== {len(picks)} Random Training Examples ===")
    for i, idx in enumerate(picks, 1):
        item = multi_ds.train_dataset[idx]
        label = int(item["output"][0]) if item["output"].size > 0 else -1
        decoded = decode_input_ids(item["input"], multi_ds.encoder, remove_specials=remove_specials)
        print(f"[{i}] idx={idx}  label={label}  len={len(item['input'])}")
        print(f"    {decoded}")

