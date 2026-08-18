#!/usr/bin/env bash
set -euo pipefail
python -c "from src.eval.ranking_metrics import run_positional_encoding_ablation; print(run_positional_encoding_ablation([]))"
