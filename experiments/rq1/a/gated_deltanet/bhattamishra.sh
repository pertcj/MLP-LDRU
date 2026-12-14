#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RQ1_A_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

BASELINE_NAME="gated_deltanet" \
TRAIN_SCRIPT="$SCRIPT_DIR/train_gdn.py" \
TASK_FAMILY="bhattamishra" \
DEFAULT_LR="1e-3" \
WRAPPER_NAME="$0" \
"$RQ1_A_DIR/run_pytorch_baseline_family.sh" "$@"
