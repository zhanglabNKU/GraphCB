#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python train.py --config configs/pokec_n.yaml --stage all
