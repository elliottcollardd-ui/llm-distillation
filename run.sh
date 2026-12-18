#!/bin/bash
# One-shot re-run: sets up Python, retrains the student, runs the clean evaluation.
# Everything is logged to run_log.txt in this folder.
cd "$(dirname "$0")" || exit 1
exec > >(tee run_log.txt) 2>&1
set -e

echo "== 1/4 Python environment"
if [ ! -d .venv ]; then python3 -m venv .venv; fi
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q pandas torch transformers datasets accelerate ollama

echo "== 2/4 Ollama"
if ! curl -s http://localhost:11434 >/dev/null; then open -a Ollama; sleep 8; fi
ollama list
python3 -c "from label import TEACHER; print('Teacher in label.py:', TEACHER)"

echo "== 3/4 Retrain student (student/ was in the Bin)"
python3 train.py

echo "== 4/4 Clean evaluation + timing"
python3 evaluate_clean.py

echo "== DONE"
