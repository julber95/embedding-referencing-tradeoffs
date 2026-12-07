#!/usr/bin/env bash
# Génère les 3 jeux de données du protocole (environ 500 000 commandes chacun).
set -euo pipefail
cd "$(dirname "$0")/.."
python data/generate.py --n-clients 100000 --cardinalite 5   --seed 42
python data/generate.py --n-clients 10000  --cardinalite 50  --seed 42
python data/generate.py --n-clients 1000   --cardinalite 500 --seed 42
