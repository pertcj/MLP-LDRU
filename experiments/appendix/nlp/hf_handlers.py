from datasets import load_dataset
import numpy as np
from typing import Optional

import jax.numpy as jnp
from transformers import AutoTokenizer


def collate_batch(batch, vocab_size: int, pad_id: int, tokenizer=None, max_len: int = 0):
    # (B, L) int32 token ids
    ids_np = np.stack([ex["input"] for ex in batch]).astype(np.int32)
    ids = jnp.asarray(ids_np, dtype=jnp.int32)

    # labels
    first = batch[0]["output"]
    if first.dtype.kind == "f":
        y_np = np.stack([ex["output"] for ex in batch]).astype(np.float32)
        y = jnp.asarray(y_np, dtype=jnp.float32)
    else:
        y_np = np.stack([ex["output"] for ex in batch]).astype(np.int32)
        y = jnp.asarray(y_np, dtype=jnp.int32)
        
    return {"input": ids, "output": y}


class HFDatasetLoader:
    def __init__(
        self,
        ds,
        batch_size: int,
        shuffle: bool,
        seed: int,
        label_col: str,
        label_map: Optional[dict],
    ):
        self.ds = ds
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.label_col = label_col
        self.label_map = label_map

    def __iter__(self):
        n = len(self.ds)
        idxs = np.arange(n)
        if self.shuffle:
            rng = np.random.default_rng(self.seed)
            rng.shuffle(idxs)
        for start in range(0, n, self.batch_size):
            cur = idxs[start:start + self.batch_size]
            batch = []
            for i in cur:
                row = self.ds[int(i)]
                ids = np.array(row["input_ids"], dtype=np.int32)

                raw_y = row.get(self.label_col, None)
                if raw_y is None:
                    y = np.array([-1], dtype=np.int32)
                else:
                    # GLUE labels are already ints; map for safety
                    y = np.array([self.label_map[int(raw_y)]], dtype=np.int32)

                batch.append({"input": ids, "output": y})
            yield batch


class HFClassificationBundle:
    def __init__(
        self,
        tokenizer,
        num_classes: int,
        pad_id: int,
        max_len: int,
        train_ds,
        val_ds,
        test_ds,
        batch_size: int,
        seed: int,
        label_col: str,
        label_map: Optional[dict],
    ):
        self.tokenizer = tokenizer
        self.output_size = num_classes
        self._pad_id = pad_id
        self._vocab_size = int(getattr(tokenizer, "vocab_size", 0)) or len(getattr(tokenizer, "encoder", {}))
        self.max_len = max_len

        self._train_ds = train_ds
        self._val_ds = val_ds
        self._test_ds = test_ds
        self._batch_size = batch_size
        self._seed = seed

        self._label_col = label_col
        self._label_map = label_map

    @property
    def pad_id(self):
        return self._pad_id

    @property
    def vocab_size(self):
        return self._vocab_size

    def create_dataloaders(self, batch_size: Optional[int] = None):
        if batch_size is None:
            batch_size = self._batch_size
        train_loader = HFDatasetLoader(
            self._train_ds, batch_size, True, self._seed,
            self._label_col, self._label_map,
        )
        val_loader = HFDatasetLoader(
            self._val_ds, batch_size, False, self._seed,
            self._label_col, self._label_map,
        )
        test_loader = HFDatasetLoader(
            self._test_ds, batch_size, False, self._seed,
            self._label_col, self._label_map,
        )
        return train_loader, val_loader, test_loader


def make_hf_classification_bundle(
    name: str,
    config: Optional[str],
    text_col: str,
    label_col: str,
    train_split: str,
    val_split: str,
    test_split: str,
    val_fraction: float,
    batch_size: int,
    lowercase: bool,
    min_freq: int,
    max_len: int,
    tokenizer_name: str = "bert-base-uncased",
    seed: int = 0,
    text_pair_col: Optional[str] = None,
) -> HFClassificationBundle:
    ds = load_dataset(name, config) if config else load_dataset(name)

    if train_split not in ds:
        raise ValueError(f"split '{train_split}' not found in dataset")

    # choose tokenizer once
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    pad_id = int(tokenizer.pad_token_id)

    # Batched map keeps tokenization out of the Python example loop.
    def preprocess(examples):
        if text_pair_col is not None:
            first_text = examples[text_col]
            second_text = examples[text_pair_col]
            if lowercase:
                first_text = [x.lower() if isinstance(x, str) else x for x in first_text]
                second_text = [x.lower() if isinstance(x, str) else x for x in second_text]
            enc = tokenizer(
                first_text,
                second_text,
                max_length=max_len,
                truncation=True,
                padding="max_length",
            )
        else:
            text = examples[text_col]
            if lowercase:
                text = [x.lower() if isinstance(x, str) else x for x in text]
            enc = tokenizer(
                text,
                max_length=max_len,
                truncation=True,
                padding="max_length",
            )
        out = {"input_ids": enc["input_ids"]}
        if label_col in examples:
            out[label_col] = examples[label_col]
        return out

    ds = ds.map(preprocess, batched=True)

    # If val/test splits are missing, create them from the train split.
    if val_split not in ds or test_split not in ds:
        base = ds[train_split]
        s1 = base.train_test_split(test_size=0.2, seed=seed)
        holdout = s1["test"]
        s2 = holdout.train_test_split(test_size=0.5, seed=seed)
        ds = ds.copy()
        ds[train_split] = s1["train"]
        ds[val_split] = s2["train"]
        ds[test_split] = s2["test"]

    train_labels = [x for x in ds[train_split][label_col] if x is not None]
    uniq = sorted(set(int(x) for x in train_labels))
    label_map = {lab: i for i, lab in enumerate(uniq)}
    num_classes = len(label_map)

    return HFClassificationBundle(
        tokenizer=tokenizer,
        num_classes=num_classes,
        pad_id=pad_id,
        max_len=max_len,
        train_ds=ds[train_split],
        val_ds=ds[val_split],
        test_ds=ds[test_split],
        batch_size=batch_size,
        seed=seed,
        label_col=label_col,
        label_map=label_map,
    )
