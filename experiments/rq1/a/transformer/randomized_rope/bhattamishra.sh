#!/usr/bin/env bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/../../run_jax_baseline_family.sh" "transformer/randomized_rope" "bhattamishra" "$@"
