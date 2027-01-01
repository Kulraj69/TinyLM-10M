#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rev=6104ab1b53920f6e2159749676073ff7d815c1fa
case "${1:-}" in
setup)
  test -d build-nanogpt || git clone https://github.com/karpathy/build-nanogpt.git
  git -C build-nanogpt checkout --detach "$rev"
  python -m pip install tiktoken numpy tqdm requests 'datasets>=2.19,<4'
  python -m pip freeze > environment.txt
  ;;
data)
  cd build-nanogpt
  test "$(git rev-parse HEAD)" = "$rev"
  test ! -d edu_fineweb10B || { echo "Inspect existing shards first"; exit 1; }
  python fineweb.py
  ;;
bench|train)
  cd build-nanogpt
  test "$(git rev-parse HEAD)" = "$rev"
  python ../configure.py "$1"
  torchrun --standalone --nproc_per_node="${GPUS:-1}" "run_$1.py" 2>&1 | tee -a "$1.log"
  ;;
*) echo "Use setup, data, bench, or train on a Linux PyTorch CUDA node"; exit 2;;
esac
