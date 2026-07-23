#!/usr/bin/env bash
# Setup rápido del proyecto myslm.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> myslm setup (root=$ROOT)"

if [[ ! -d .venv ]]; then
  echo "==> creando .venv"
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo "==> instalando requirements.txt (CPU-friendly; para CUDA usá requirements-cuda.txt)"
pip install --upgrade pip
pip install -r requirements.txt
if ! python -c "import torch" 2>/dev/null; then
  echo "==> instalando torch CPU"
  pip install torch --index-url https://download.pytorch.org/whl/cpu
fi

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "==> creado .env desde .env.example"
else
  echo "==> .env ya existe (sin tocar)"
fi

if [[ ! -f lavoztextodump.txt ]]; then
  if [[ -f data/lavoztextodump.txt.gz ]]; then
    echo "==> descomprimiendo corpus → lavoztextodump.txt"
    gzip -dc data/lavoztextodump.txt.gz > lavoztextodump.txt
  else
    echo "ERROR: falta data/lavoztextodump.txt.gz" >&2
    exit 1
  fi
else
  echo "==> lavoztextodump.txt ya existe"
fi

echo "==> listo"
echo "    source .venv/bin/activate"
echo "    make check"
echo "    # o abrí notebooks/01_skipgram_didactico.ipynb"
echo "    # CUDA: pip install -r requirements-cuda.txt"
