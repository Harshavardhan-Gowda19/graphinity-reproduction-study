#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
run_dir="${1:-results/gpu-pilot}"
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.__version__, torch.cuda.get_device_name(0))'
python scripts/fetch_release.py
python scripts/train.py --device cuda --out "$run_dir"
python scripts/compare.py --run "$run_dir"
cat "$run_dir/metrics.csv"
