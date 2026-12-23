#!/usr/bin/env bash
# Novium RAG Dataset Compiler - one-line installer (Linux/macOS)
# Usage: bash install.sh
set -euo pipefail
REPO="https://github.com/Invarisum/Novium-RAG-Dataset-compiler.git"
DEST="${NOVIUM_RAG_HOME:-$HOME/.novium/rag-compiler}"

command -v git >/dev/null 2>&1 || { echo "git required" >&2; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "python3 >=3.10 required" >&2; exit 1; }

if [ ! -d "$DEST/.git" ]; then
  git clone --depth 1 "$REPO" "$DEST"
fi
cd "$DEST"
git pull --ff-only >/dev/null 2>&1 || true

python3 -m pip install -r requirements.txt
echo "Novium RAG Dataset Compiler installed at $DEST"
echo "Run: python3 cli.py --help   (or: nupm x dataset-compiler --help)"
