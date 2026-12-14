# RQ1b ListOps Experiments

This directory contains the ListOps generator, TSV training script, and release runner used for the RQ1b experiments.

## Data Layout

`run_listops.sh` expects ListOps data under:

```text
experiments/rq1/b/listops_data/
|-- training/
|   |-- 100k-3-9-5-40_train.tsv
|   |-- 100k-3-9-5-40_val.tsv
|   |-- 500k-3-9-5-40_train.tsv
|   |-- 500k-3-9-5-40_val.tsv
|   |-- 1M-3-9-5-40_train.tsv
|   `-- 1M-3-9-5-40_val.tsv
`-- test/
    `-- 10k-{depth}-{max_args}-{min_length}-{max_length}_test.tsv
```

The TSVs are generated artifacts and are not tracked.

The test grid uses length buckets `5-20`, `21-40`, `41-60`, `61-80`, `81-100`, and `101-200` across max depths 3 and 5 and max arguments 9 and 14. The two `max_depth=3`, `max_args=9` high-length buckets, `10k-3-9-81-100_test.tsv` and `10k-3-9-101-200_test.tsv`, are not included or expected by the runner; this configuration makes those buckets impractical to generate in the same way as the rest of the grid.

## Data Generation

Install the ListOps optional dependencies:

```bash
pip install -e ".[listops]"
```

Generate the three training datasets from the repository root:

```bash
python experiments/rq1/b/listops.py \
  --task 100k-3-9-5-40 \
  --num_train_samples 100000 \
  --num_valid_samples 2048 \
  --num_test_samples 0 \
  --max_depth 3 \
  --max_args 9 \
  --min_length 5 \
  --max_length 40 \
  --output_dir experiments/rq1/b/listops_data/training

python experiments/rq1/b/listops.py \
  --task 500k-3-9-5-40 \
  --num_train_samples 500000 \
  --num_valid_samples 5000 \
  --num_test_samples 0 \
  --max_depth 3 \
  --max_args 9 \
  --min_length 5 \
  --max_length 40 \
  --output_dir experiments/rq1/b/listops_data/training

python experiments/rq1/b/listops.py \
  --task 1M-3-9-5-40 \
  --num_train_samples 1000000 \
  --num_valid_samples 2048 \
  --num_test_samples 0 \
  --max_depth 3 \
  --max_args 9 \
  --min_length 5 \
  --max_length 40 \
  --output_dir experiments/rq1/b/listops_data/training
```

These commands use the training parameters reported for RQ1b:

```text
num_train_samples: 100k, 500k, 1M
max_depth: 3
max_args: 9
min_length: 5
max_length: 40
```

Generate the 22 test sets (10k samples each) into `listops_data/test`. The two `max_depth=3`, `max_args=9` buckets above length 80 are skipped:

```bash
for depth in 3 5; do
  for args in 9 14; do
    for bucket in 5-20 21-40 41-60 61-80 81-100 101-200; do
      lo=${bucket%-*}; hi=${bucket#*-}
      if [[ $depth == 3 && $args == 9 && $lo -gt 80 ]]; then continue; fi
      python experiments/rq1/b/listops.py \
        --task "10k-$depth-$args-$bucket" \
        --num_test_samples 10000 \
        --max_depth "$depth" \
        --max_args "$args" \
        --min_length "$lo" \
        --max_length "$hi" \
        --output_dir experiments/rq1/b/listops_data/test
    done
  done
done
```

## Running Experiments

After the training and test TSVs have been generated, run:

```bash
./experiments/rq1/b/run_listops.sh --gpu 0
```

The runner trains MLP-LDRU, LSTM, and Transformer encoder variants with ALiBi, sinusoidal, and no positional encoding. Outputs are written under `outputs/listops`.

Use `--help` to restrict models, seeds, train files, or test configurations:

```bash
./experiments/rq1/b/run_listops.sh --help
```
