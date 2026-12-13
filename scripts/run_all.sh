#!/usr/bin/env bash
set -euo pipefail

DATA="${DATA:-data}"
OUT="${OUT:-output}"

python scripts/extract_conditions.py --data_path "$DATA" --output_path "$OUT" "$@"
python scripts/run_benchmark.py --data_path "$DATA" --output_path "$OUT" "$@"
python scripts/evaluate.py --data_path "$DATA" --output_path "$OUT" --condition_metrics "$@"
python scripts/summarize.py --output_path "$OUT"
python scripts/make_figure.py --data_path "$DATA" --output_path "$OUT"
