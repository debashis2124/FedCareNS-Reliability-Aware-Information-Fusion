#!/bin/bash
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
python fedcarens_v3.py --mode pilot --datasets bloodmnist --data-dir data --out-dir pilot_v3
