# Installation

```bash
conda create --name mlp-ldru python=3.10
conda activate mlp-ldru

# If pip wasn't already installed
conda install pip

# Installing the package should install the required dependencies automatically
pip install -e .

# Optional Installs
pip install -e ".[listops]"  # For ListOps experiments
pip install -e ".[nlp]"      # For NLP appendix experiments
pip install -e ".[pytorch-baselines]"  # For Gated DeltaNet, KDA, and BBT-GRC baselines

# (Optional) Upgrade JAX version to GPU-ready version
pip install --upgrade "jax[cuda12_pip]" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
```

# Repository Contents

```text
.
|-- pyproject.toml              # Package metadata, install requirements, and optional dependency groups.
|-- README.md                   # Installation, usage, and experiment reproduction instructions.
|-- models/                     # MLP-LDRU and RT-MLP-LDRU checkpoints for RQ2 tree generalization evaluation.
|-- outputs/                    # Where experiment logs, checkpoints, and summaries are written.
|-- experiments/
|   |-- rq1/a/                  # Main regular-language architecture comparison scripts.
|   |   |-- run_pytorch_baseline_family.sh # Shared runner for PyTorch-only regular-language baselines.
|   |-- rq1/b/                  # ListOps data generation and training scripts.
|   |   `-- run_listops.sh      # Reproduce the RQ1b ListOps sweep.
|   |-- rq2/                    # Tree generalization evaluation wrappers.
|   |   |-- train_rt_mlp_ldru_models.sh # Train selected RT-MLP-LDRU checkpoints for RQ2.
|   |   |-- run_tree_eval_dir.sh # Evaluate all matching checkpoints in a directory.
|   |   `-- run_tree_eval.sh     # Evaluate one checkpoint with an explicit task or eval data.
|   |-- rq3/                    # Training sequence length experiments.
|   |-- rq4/                    # MLP-LDRU reduction operator ablation scripts.
|   |-- appendix/nlp/           # HuggingFace NLP appendix experiments.
|   |   |-- train_nlp.py        # Public entry point for MLP-LDRU and Transformer NLP runs.
|   |   |-- hf_handlers.py      # HuggingFace classification dataset loading, tokenization, and batching utilities.
|   |   |-- run_nlp_tasks.sh    # Reproduce the evaluated NLP appendix task sweep.
|   |   `-- README.md           # NLP-specific install notes and example commands.
|   |-- ldru_optimizer_ablation.sh
|   `-- regulargpt_sweep.sh
|-- mlp_ldru/
|   |-- models/                 # Model implementations: MLP-LDRU, RT-MLP-LDRU, RNN/LSTM, Transformer, SD-SSM, S5 wrapper.
|   |-- tasks/                  # Formal-language task definitions used by the main experiments.
|   |-- training/               # Core training loop, curricula, constants, and runnable example module.
|   `-- eval/                   # Tree bracketing evaluation utilities.
|-- LICENSE                     # Apache License 2.0.
`-- .gitignore
```

# Usage

## Quick Examples

Here are some quick example commands for training MLP-LDRU and other models on different tasks. These examples use smaller parameters that are capable of running on a laptop for demonstration purposes. For larger models (like those from the paper), consider using a GPU:

### Parity Check
Train an MLP-LDRU to perform parity checking (counting 1s modulo 2):
```bash
python -m mlp_ldru.training.example --architecture ldru --task parity_check --steps 10000 --embedding_dim 16 --batch_size 8 --sequence_length 20
```

### Modular Arithmetic
Train an MLP-LDRU to compute the answer to modular arithmetic problems (mod 5):

```bash
python -m mlp_ldru.training.example --architecture ldru --task modular_arithmetic --mod 5 --steps 1000000 --embedding_dim 64 --batch_size 16
```

### $D_4$
Train an MLP-LDRU model on the $D_4$ task (Dyck-1 language with max stack depth 4):

```bash
python -m mlp_ldru.training.example --architecture ldru --task d_n --n 4 --steps 20000 --embedding_dim 32 --batch_size 16 --max_range_test_length 100
```

### $P_{4,2}$
Train an MLP-LDRU model on the $P_{4,2}$ task (prefix of length 4 with 2 symbols):

```bash
python -m mlp_ldru.training.example --architecture ldru --task n_prefix_symbols --n 4 --steps 10000 --embedding_dim 64 --batch_size 32 --num_symbols 2
```

## Available Tasks

The following regular language recognition tasks are available:

- `parity_check`: Count 1s modulo 2
- `modular_arithmetic`: Evaluate modular arithmetic expressions modulo N (specify with `--mod N`)
- `even_pairs`: Even number of consecutive symbol pairs
- `cycle_navigation`: Navigate cycles in a graph
- `n_prefix_symbols`: Recognize N-prefix S-symbol patterns (specify with `--n N` and `--num_symbols S`)
- `tomita_1` through `tomita_7`: Tomita grammars
- `d_n`: $D_n$ regular language (specify with `--n N`)
- `abab_star`: Bhattamishra 1, recognize $(abab)^\ast$
- `aa_bb_cc_dd_ee`: Bhattamishra 2, recognize $aa^\ast bb^\ast cc^\ast dd^\ast ee^\ast$
- `ab_star_d_bc_star`: Bhattamishra 3, recognize $(a|b)^\ast d (b|c)^\ast$
- `abc_star_a_c_star`: Bhattamishra 4, recognize $(a|b|c)^\ast a c^\ast$

See the appendix for more details on these tasks. Note: We did not evaluate `tomita_1` (equivalent to $0^\ast$) and `tomita_2` (equivalent to `d_1`) as they are both trivial tasks (accepting very specific sequences only).

## Available Architectures

- `ldru`: MLP-LDRU (default, ours)
- `rt_ldru`: RT-MLP-LDRU, MLP-LDRU trained on a mixture of balanced and random binary-tree reductions (used in RQ2)
- `rnn`: Vanilla RNN (Elman 1990)
- `lstm`: LSTM (Hochreiter & Schmidhuber 1997)
- `transformer_encoder`: Transformer encoder (Vaswani et al. 2017)
- `sdssm`: Selective Dense State Space Model (Terzić et al. 2025)
- `s5`: S5 State Space Model (requires separate installation from authors' GitHub repository; Smith et al. 2023)
- `regulargpt`: RegularGPT (Chi et al. 2023), instantiate using `transformer_encoder` with `--num_layers 0`.
- `gated_deltanet`: Gated DeltaNet (implemented in PyTorch; Yang et al. 2025)
- `kda`: Kimi Delta Attention (implemented in PyTorch; Kimi Team et al. 2025)
- `bbt-grc`: BBT-GRC (implemented in PyTorch; Chowdhury & Caragea 2023)

## Common Parameters

- `--task`: Task name (required)
- `--steps`: Number of training steps (default: 100,000)
- `--embedding_dim`: Model embedding dimension (default: 64)
- `--batch_size`: Training batch size (default: 256)
- `--sequence_length`: Training sequence length (default: 40)
- `--architecture`: Model architecture (default: "ldru")
- `--lr`: Learning rate (default: 1e-3)
- `--seed`: Random seed (default: 0)
- `--max_range_test_length`: Maximum length for generalization testing (default: 500)
- `--num_layers`: Number of layers (default: 1)
- `--dropout_prob`: Dropout probability (default: 0.25)
- `--optimizer`: Optimizer - "amsgrad", "adam", "radam", "sgd" (default: "amsgrad")
- `--l2_lambda`: L2 regularization strength (default: 0.0)
- `--save` / `--save-path`: Save the trained parameters and results to the given directory (default: not saved; current directory if `--save-path` is omitted)
- `--eval_data_path`: Evaluate on pre-generated evaluation data instead of sampling it during evaluation
- `--no-range-eval`: Skip the evaluation over lengths up to `--max_range_test_length`
- `--pad_to_length`: Pad training sequences to the maximum training length (reduces JIT recompilation)

## Architecture-Specific Parameters

### MLP-LDRU
- `--operator`: Binary operator type - "MLP", "elementwise_sum", "gated_sum", "linear", "GRC" (default: "MLP")

### RT-MLP-LDRU
- `--rt_tree_mode`: Tree distribution used for training - "balanced", "random", "mixed" (default: "mixed")
- `--rt_random_tree_prob`: Probability of a random tree when `--rt_tree_mode` is "mixed" (default: 0.5)
- `--rt_eval_tree_mode`: Tree distribution used for evaluation during training (default: "balanced")

### Transformer Encoder / RegularGPT
- `--num_heads`: Number of attention heads (default: 4)
- `--num_layers`: Number of transformer layers (default: 1, use 0 to specify RegularGPT)
- `--positional_encodings`: Use positional encodings (default: None, options: "sin_cos", "alibi", "noisy_rotary", see positional_encodings.py)

RegularGPT-specific parameters:
- `--thickness`: Thickness of adaptive layers in RegularGPT (default: 1)
- `--chunk_size`: Chunk size for RegularGPT (default: 0, i.e. disabled; RegularGPT uses 2)
- `--share_weight`: Share weights in adaptive layers (default: False; recommended: True for RegularGPT)

### SD-SSM
- `--num_t_matrices`: Number of transition matrices (default: 8)

## Logging

- `--use_tensorboard`: Enable TensorBoard logging for gradient information, loss, and training accuracy (default: False)
- `--validate`: Enable validation during training - samples 1024 sequences of length `--max_range_test_length` (default 500) and validates every 1000 steps (default: False)

## Output

The script will output training progress and final evaluation results. The OOD accuracy is printed at the end of training, which is the average accuracy on sequences longer than the training length (from `sequence_length`+1 to `max_range_test_length`). The ID accuracy (lengths 1 to `sequence_length`) is printed as well. With `--save`, the parameters are written as a `.pkl` file alongside a `.pkl_results.json` file containing the training and per-length evaluation results.


# Reproducing Paper Results

This section provides detailed instructions for reproducing the experimental results reported in the main paper and appendix.

## Experiment Organization

The experiments are organized by research questions in the `experiments/` directory:

- **`rq1/`**: Main architecture comparison (**RQ1**) - MLP-LDRU vs baselines across all task families
   - (a) Regular tasks
   - (b) ListOps
- **`rq2/`**: Tree generalization evaluation (**RQ2**) - Does MLP-LDRU or RT-MLP-LDRU generalize across different binary-tree bracketings?
- **`rq3/`**: Training sequence length analysis (**RQ3**) - Impact of longer training sequences
- **`rq4/`**: Reduction operator ablation study (**RQ4**) - Comparison of different binary operators
- **`appendix/nlp/`**: HuggingFace NLP appendix experiments for MLP-LDRU and Transformer encoder on CoLA, SST-2, MRPC, QQP, MNLI with matched/mismatched evaluation, QNLI, AG News, and DBPedia. See `experiments/appendix/nlp/README.md`.

## Main Paper Results

### **RQ1a**: Regular Task Architecture Comparison

Experiments for comparing the MLP-LDRU against baseline architectures (RNN, LSTM, Transformer, RegularGPT, S5, SD-SSM, Gated DeltaNet, KDA, and BBT-GRC) across 25 regular tasks. Gated DeltaNet, KDA, and BBT-GRC use PyTorch-only scripts and require the `pytorch-baselines` optional dependency group.
BBT-GRC follows the implementation used in the RIR-GRC paper codebase so that the baseline is run as originally proposed, with 64-dimensional embeddings and hidden states. The Transformer baseline has separate script sets for NoPE, ALiBi, and randomized RoPE.

The main comparison scripts are organized by architecture in `experiments/rq1/a/`:

```bash
experiments/rq1/a/
├── ldru/          # MLP-LDRU results
├── lstm/          # LSTM baseline
├── rnn/           # RNN baseline
├── transformer/   # Transformer baseline
│   ├── nope/      # Transformer with no positional encoding
│   ├── alibi/     # Transformer with ALiBi
│   └── randomized_rope/ # Transformer with randomized RoPE
├── regulargpt/    # RegularGPT baseline
├── s5/            # S5 baseline (SSM, requires separate installation)
├── sdssm/         # SD-SSM baseline
├── gated_deltanet/ # Gated DeltaNet PyTorch baseline
├── kda/           # Kimi Delta Attention training and checkpoint evaluation
└── bbt-grc/       # BBT-GRC PyTorch baseline
```

The aggregate runner covers these task families.

- **`d_n`**: $D_n$ languages ($n=2,3,4,6,8,12$)
- **`deletang`**: Delétang et al. tasks (even pairs, modular arithmetic, parity check, cycle navigation)
- **`bhattamishra`**: Bhattamishra 1–4 (`abab_star`, `aa_bb_cc_dd_ee`, `ab_star_d_bc_star`, `abc_star_a_c_star`)
- **`prefix`**: Prefix languages $P_{p,q}$
- **`tomita`**: Tomita grammars (3,4,5,6,7)

RQ1a scripts write logs and summaries under `outputs/rq1/a/<architecture>/<task-family>/`; PyTorch baseline wrappers use `outputs/rq1/a/pytorch_baselines/<baseline>/<task-family>_<timestamp>/`.
Before running the PyTorch-only Gated DeltaNet, KDA, or BBT-GRC baselines, generate their datasets with `./experiments/rq1/a/make_torch_training_datasets.sh`, which writes `train_data/<task>/` and `eval_data/<task>/`; pass `--no-eval-generation` to generate training shards only.

### Running Main Comparison Experiments

To reproduce the full RQ1a sweep, run the aggregate wrapper from the repository root:

```bash
./experiments/rq1/a/run_all_rq1a.sh --gpu 0
```

Use `--skip-pytorch` when `.[pytorch-baselines]` is not installed. Use `--architectures` and `--families` to restrict the sweep, for example:

```bash
./experiments/rq1/a/run_all_rq1a.sh --gpu 0 --skip-pytorch
./experiments/rq1/a/run_all_rq1a.sh --gpu 0 --architectures "ldru transformer/randomized_rope" --families "d_n deletang"
```

To train a single task on the nine JAX models (the PyTorch baselines Gated DeltaNet,
KDA, and BBT-GRC are excluded), use `train_task.sh`:

```bash
./experiments/rq1/a/train_task.sh --task ab_star_d_bc_star --gpu 0 \
    --output-dir outputs/rq1/a/single_task
./experiments/rq1/a/train_task.sh --task abc_star_a_c_star --gpu 0 \
    --models "rnn lstm transformer/alibi regulargpt s5 sdssm" --seeds "0,1,2" \
    --output-dir outputs/rq1/a/single_task
```

Seeds default to `0 1 2`; models default to all nine JAX configurations: MLP-LDRU,
RNN, LSTM, the three Transformer variants, RegularGPT, S5, and SD-SSM. Each task uses
the paper's settings: $D_n$ tasks use learning rate `1e-4` and all other tasks `1e-3`
(RegularGPT and SD-SSM use `1e-4` throughout), and Modular Arithmetic and $D_n$ with
$n \ge 4$ train for 1M steps while the other tasks train for 100k. Use `--n` for the
$D_n$ depth or prefix length and `--num-symbols` for the prefix alphabet size.
Each run saves model parameters (`*.pkl`), `run.out`, and `run.err`
under `<output-dir>/<task-configuration>/<model>/seed<seed>/`. Reusing a directory replaces that
run's logs; commands and status are appended to `<output-dir>/experiment_log.txt`.
Use `--dry-run` to inspect commands, `--python` to select an interpreter, and
`-- --steps 1000` (for example) to override trainer settings. Runs continue after
a training failure, and the script exits nonzero if any run failed.

### Running KDA and Gated DeltaNet

Use a CUDA environment with Flash Linear Attention installed.

```bash
./experiments/rq1/a/run_all_rq1a.sh --gpu 0 --architectures "kda gated_deltanet"
```

Both trainers use AMSGrad with zero L2 by default. The family wrappers use a learning rate of `1e-4` for the Dyck tasks and `1e-3` elsewhere. Each run writes a checkpoint under `<results-dir>/<task>_<seed>_checkpoints/final.pt` and a JSON file with per-length accuracies and ID/OOD means. For validation logging, pass `-- --validate-root DIR` to a family wrapper. Each task's validation NPZ files belong in `DIR/<task>/`.

To reevaluate a KDA checkpoint with the standalone evaluator, pass the directory containing the task's evaluation NPZ files.

```bash
python experiments/rq1/a/kda/eval_kda.py \
  --checkpoint path/to/final.pt --eval-root eval_data/even_pairs \
  --output outputs/kda-even-pairs.json
```

Use `--batch-size` or `--max-batch-tokens` to limit GPU memory use.

### **RQ1b**: ListOps

ListOps experiments use TSV datasets generated by `experiments/rq1/b/listops.py`. The release runner expects datasets under `experiments/rq1/b/listops_data`. See `experiments/rq1/b/README.md` for the exact training- and test-data generation commands.

```bash
pip install -e ".[listops]"
./experiments/rq1/b/run_listops.sh --gpu 0
```

The runner writes logs, checkpoints, and summaries to `outputs/listops`. It runs the RQ1b ListOps sweep for MLP-LDRU, LSTM, and Transformer encoder variants with ALiBi, sinusoidal, and no positional encoding. The default test grid covers max depths 3 and 5, max arguments 9 and 14, and length buckets $[5, 20]$, $[21, 40]$, $[41, 60]$, $[61, 80]$, $[81, 100]$, and $[101, 200]$, except that the `max_depth=3`, `max_args=9` buckets for $[81, 100]$ and $[101, 200]$ are omitted because they are impractical to generate under those constraints. These buckets correspond to separate TSV files identified by filename. RIR-GRC and BBT-GRC ListOps runs are not included here because those experiments were run directly with the original implementation from the RIR-GRC paper.

### **RQ2**: Tree Generalization Evaluation

This evaluation tests whether trained MLP-LDRU checkpoints generalize under alternate binary-tree bracketings of the same input sequence. It evaluates the faithful balanced tree, randomly sampled binary trees, and the fully left-branching sequential tree. Random-tree evaluation uses 8 trees per sequence.

To evaluate all checkpoints in a directory, run:

```bash
./experiments/rq2/run_tree_eval_dir.sh --gpu 0
```

The wrapper reads checkpoints from `models/mlp-ldru/`, writes JSON results to `outputs/rq2/tree-eval`, uses ReLU checkpoints, evaluates 512 sampled sequences per length, buckets by padded length, and runs 4 checkpoint workers. Override those settings when needed:

```bash
./experiments/rq2/run_tree_eval_dir.sh \
  --gpu 0 \
  --model-dir models/mlp-ldru \
  --output-dir outputs/rq2/tree-eval \
  --activation relu \
  --tree-modes balanced,random,sequential \
  --num-random-trees 8 \
  --max-workers 4
```

MLP-LDRU checkpoints trained with the RQ1a scripts are saved in per-run subdirectories under `outputs/rq1/a/ldru/`. To evaluate them, pass `--model-dir outputs/rq1/a/ldru --pattern '**/*.pkl'`.

RT-MLP-LDRU denotes MLP-LDRU trained with a 50/50 mixture of balanced and random binary-tree reductions. We trained RT-MLP-LDRU only for the tasks where ordinary MLP-LDRU did not show generalization to random trees, not for every RQ1a task.

To train the selected RT-MLP-LDRU checkpoints:

```bash
./experiments/rq2/train_rt_mlp_ldru_models.sh --gpu 0
```

Those checkpoints are saved to `models/rt-mlp-ldru/` with filenames that include the internal architecture id, for example `D4_rt_ldru_MLP_seq40_s0_params_1208110826.pkl`. Evaluate them with the same directory runner, changing only the output directory if desired:

```bash
./experiments/rq2/run_tree_eval_dir.sh \
  --gpu 0 \
  --model-dir models/rt-mlp-ldru \
  --output-dir outputs/rq2/rt-tree-eval \
  --activation relu \
  --tree-modes balanced,random,sequential \
  --num-random-trees 8 \
  --max-workers 4
```

### **RQ3**: Training Sequence Length Analysis

Analyze how longer training sequences influence length generalization performance.

```bash
# You must execute from the top-level directory

# MLP-LDRU with varying training sequence lengths (40, 60, 100, 150)
./experiments/rq3/ldru_d_n.sh --gpu 0

# RNN baseline with varying training sequence lengths
./experiments/rq3/rnn_d_n.sh --gpu 0
```

These experiments test $D_n$ tasks ($n=4,6,8,12$) with different training sequence lengths. For maximum training length $L$, OOD accuracy is evaluated over lengths $L+1$ to 500.
Logs and summaries are written to `outputs/rq3`.

### **RQ4**: Reduction Operator Ablation

Compare element-wise sum, gated sum, concatenation with a linear projection, GRC, and the MLP operator across all 25 regular task configurations and three seeds. The runner trains the four alternative operators and reuses the RQ1a MLP checkpoints.

```bash
./experiments/rq4/ldru_operators.sh --gpu 0
```

The default MLP source is `outputs/rq1/a/ldru/`. Use `--mlp-model-dir DIR` to read the MLP checkpoints from another directory and `--eval-only` to evaluate previously trained operators. Supply one checkpoint per operator, task, and seed.

The evaluator uses balanced, random, and sequential bracketings with eight sampled random trees per sequence. Under `outputs/rq4/ldru_operators/tree-eval/`, `ood_by_task.tsv` reports the three seed scores and their mean and standard deviation for lengths 41–500. `ood_mean.tsv` reports the mean across the 25 tasks.

### NLP Appendix

The NLP appendix experiments are released under `experiments/appendix/nlp/`. They cover CoLA, SST-2, MRPC, QQP, MNLI matched/mismatched evaluation, QNLI, AG News, and DBPedia.

```bash
pip install -e ".[nlp]"
./experiments/appendix/nlp/run_nlp_tasks.sh --gpu 0
```

The runner writes logs, checkpoints, and summaries to `outputs/nlp`. It runs the evaluated MLP-LDRU model and Transformer encoder variants with ALiBi, sinusoidal, and no positional encoding across five seeds. See `experiments/appendix/nlp/README.md` for direct single-run commands and dataset presets.

# Code Reference
This repository builds upon implementations from:
- Delétang et al. (2023) - Training framework: [google-deepmind/neural_networks_chomsky_hierarchy](https://github.com/google-deepmind/neural_networks_chomsky_hierarchy)
- Chi et al. (2023) - RegularGPT architecture: [chijames/regular_gpt](https://github.com/chijames/regular_gpt)
- Terzić et al. (2025) - SD-SSM architecture: [IBM/selective-dense-state-space-model](https://github.com/IBM/selective-dense-state-space-model)
- Smith et al. (2023) - S5 architecture: [lindermanlab/S5](https://github.com/lindermanlab/S5)
- Chowdhury and Caragea (2023) - BBT-GRC architecture: [JRC1995/BeamRecursionFamily](https://github.com/JRC1995/BeamRecursionFamily)
- Yang et al. (2025) - Gated DeltaNet (via Flash Linear Attention): [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
- Kimi Team et al. (2025) - Kimi Delta Attention (via Flash Linear Attention): [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)
- Tay et al. (2021) - ListOps data generation: [google-research/long-range-arena](https://github.com/google-research/long-range-arena)

No RIR-GRC scripts are included. All RIR-GRC experiments, and the ListOps BBT-GRC runs, used the original implementation by Chowdhury and Caragea (2023) in [JRC1995/BeamRecursionFamily](https://github.com/JRC1995/BeamRecursionFamily). The BBT-GRC implementation in this repository is a direct port of that code.

# License

This code is released under the Apache License 2.0; see `LICENSE`. Files derived from third-party code remain under their original licenses, stated at the top of each file.
