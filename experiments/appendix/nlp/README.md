# NLP Appendix Experiments

This directory contains the HuggingFace NLP experiments used for the appendix comparisons between MLP-LDRU and Transformer encoder baselines.

## Installation

From the repository root:

```bash
python -m pip install -e ".[nlp]"
```

## Supported Models

- `ldru`: MLP-LDRU.
- `transformer_encoder`: Transformer encoder baseline.

The release runner evaluates `ldru`, `transformer_alibi`, `transformer_sin_cos`, and `transformer_nope`. The Transformer variants all call `train_nlp.py` with `--architecture transformer_encoder` and differ only in `--positional_encodings`.

## Supported Dataset Presets

The evaluated datasets are:

- `ag_news`
- `dbpedia_14`
- GLUE via `nyu-mll/glue` with subsets `cola`, `sst2`, `mrpc`, `qqp`, `mnli`, and `qnli`

The trainer automatically selects text columns for those datasets. For `mnli`, it trains once on the shared MNLI training split and reports matched and mismatched evaluation metrics from the same trained model. Other HuggingFace datasets can be used by passing `--hf_text_col`, optionally `--hf_text_pair_col`, and `--hf_label_col`, but they were not part of the reported appendix evaluation.

## Reproduce Evaluated Tasks

Run from the repository root:

```bash
./experiments/appendix/nlp/run_nlp_tasks.sh --gpu 0
```

The runner uses the task-specific sequence lengths, learning rates, batch sizes, and training steps reported in the appendix. It runs all evaluated datasets across five seeds and writes logs, checkpoints, TensorBoard files, and a summary to `outputs/nlp`.

## Example Commands

Run from the repository root.

### AG News

```bash
python experiments/appendix/nlp/train_nlp.py --hf_dataset ag_news --architecture ldru
python experiments/appendix/nlp/train_nlp.py --hf_dataset ag_news --architecture transformer_encoder
```

### DBPedia

```bash
python experiments/appendix/nlp/train_nlp.py --hf_dataset dbpedia_14 --architecture ldru
python experiments/appendix/nlp/train_nlp.py --hf_dataset dbpedia_14 --architecture transformer_encoder
```

### GLUE Single-Input Tasks

```bash
python experiments/appendix/nlp/train_nlp.py --hf_dataset nyu-mll/glue --hf_subset cola --architecture ldru
python experiments/appendix/nlp/train_nlp.py --hf_dataset nyu-mll/glue --hf_subset sst2 --architecture ldru
python experiments/appendix/nlp/train_nlp.py --hf_dataset nyu-mll/glue --hf_subset sst2 --architecture transformer_encoder
```

### GLUE Pair-Input Tasks

```bash
python experiments/appendix/nlp/train_nlp.py --hf_dataset nyu-mll/glue --hf_subset mrpc --architecture ldru
python experiments/appendix/nlp/train_nlp.py --hf_dataset nyu-mll/glue --hf_subset qqp --architecture transformer_encoder
python experiments/appendix/nlp/train_nlp.py --hf_dataset nyu-mll/glue --hf_subset mnli --architecture ldru
python experiments/appendix/nlp/train_nlp.py --hf_dataset nyu-mll/glue --hf_subset mnli --architecture transformer_encoder
python experiments/appendix/nlp/train_nlp.py --hf_dataset nyu-mll/glue --hf_subset qnli --architecture ldru
```

## Common Options

- `--steps`: Number of training steps.
- `--batch_size`: Batch size.
- `--embedding_dim`: Embedding dimension.
- `--num_layers`: Number of Transformer encoder layers.
- `--num_heads`: Number of Transformer attention heads.
- `--hf_max_length`: Tokenized sequence length.
- `--hf_tokenizer_name`: HuggingFace tokenizer name, default `bert-base-uncased`.
- `--use_tensorboard`: Enable TensorBoard logging.
- `--no_save`: Skip checkpoint and metadata writing.
- `--positional_encodings`: Use positional encoding for Transformer encoder.

Direct `train_nlp.py` runs use local defaults under `experiments/appendix/nlp/`. The reproduction runner overrides those paths and writes to `outputs/nlp`.
