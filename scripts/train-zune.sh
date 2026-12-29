#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${ROOT}/datasets"
TRAIN_ROOT="${DATA_ROOT}/train"
EVAL_ROOT="${ROOT}/datasets-evaluation"

command -v curl >/dev/null || { echo "curl is required." >&2; exit 1; }
command -v python3 >/dev/null || { echo "python3 is required." >&2; exit 1; }

mkdir -p "${TRAIN_ROOT}/wikitext-2" "${TRAIN_ROOT}/gsm8k" "${EVAL_ROOT}/gsm8k"

echo "Downloading WikiText-2 (raw-v1)..."
python3 "${ROOT}/scripts/download-wikitext.py" "${ROOT}/.dataset-downloads/wikitext-2"
cp "${ROOT}/.dataset-downloads/wikitext-2/train.txt" "${TRAIN_ROOT}/wikitext-2/train.txt"
cp "${ROOT}/.dataset-downloads/wikitext-2/valid.txt" "${EVAL_ROOT}/wikitext-valid.txt"
cp "${ROOT}/.dataset-downloads/wikitext-2/test.txt" "${EVAL_ROOT}/wikitext-test.txt"

echo "Downloading GSM8K JSONL..."
curl --fail --location --retry 3 \
  "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl" \
  --output "${TRAIN_ROOT}/gsm8k/train.jsonl"
curl --fail --location --retry 3 \
  "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl" \
  --output "${EVAL_ROOT}/gsm8k/test.jsonl"

# Fail here instead of launching a training run with an empty dataset.
if ! find "${TRAIN_ROOT}" -type f \( -name '*.txt' -o -name '*.jsonl' \) -size +0c -print -quit | grep -q .; then
  echo "No non-empty training .txt or .jsonl files were downloaded." >&2
  exit 1
fi

echo
echo "Datasets are ready."
echo "Training:   ${TRAIN_ROOT}"
echo "Evaluation: ${EVAL_ROOT} (not included in training)"
echo "Next: dotnet run --project cli/Zune.Cli -- train --data datasets/train"
