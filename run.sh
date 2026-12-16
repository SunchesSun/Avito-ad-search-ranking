#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

mode=${1:-all}
if [[ $# -gt 1 || ! "$mode" =~ ^(train|predict|all)$ ]]; then
    echo "Используйте bash run.sh [train|predict|all]" >&2
    exit 2
fi

python=.venv-final/bin/python
if [[ ! -x "$python" ]]; then
    python3.12 -m venv .venv-final
    "$python" -m pip install -r requirements.txt
fi

if [[ "$mode" != predict ]]; then
    "$python" scripts/prepare.py
    "$python" scripts/train.py
fi
if [[ "$mode" != train ]]; then
    "$python" scripts/predict.py
fi
