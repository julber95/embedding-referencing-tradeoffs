#!/usr/bin/env bash
# Generate the protocol's 3 datasets (about 500,000 orders each).
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python data/generate.py --n-customers 100000 --cardinality 5   --seed 42
uv run python data/generate.py --n-customers 10000  --cardinality 50  --seed 42
uv run python data/generate.py --n-customers 1000   --cardinality 500 --seed 42
