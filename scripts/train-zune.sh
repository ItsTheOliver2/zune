#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${ROOT}/datasets"
TRAIN_ROOT="${DATA_ROOT}/pretraining"
INSTRUCTION_ROOT="${ROOT}/datasets-instruction/gsm8k"
EVAL_ROOT="${ROOT}/datasets-evaluation"

command -v curl >/dev/null || { echo "curl is required." >&2; exit 1; }
command -v python3 >/dev/null || { echo "python3 is required." >&2; exit 1; }

mkdir -p "${TRAIN_ROOT}/wikitext-2" "${INSTRUCTION_ROOT}" "${EVAL_ROOT}/wikitext-valid" "${EVAL_ROOT}/wikitext-test" "${EVAL_ROOT}/gsm8k"

echo "Downloading WikiText-2 (raw-v1)..."
python3 "${ROOT}/scripts/download-wikitext.py" "${ROOT}/.dataset-downloads/wikitext-2"
cp "${ROOT}/.dataset-downloads/wikitext-2/train.txt" "${TRAIN_ROOT}/wikitext-2/train.txt"
cp "${ROOT}/.dataset-downloads/wikitext-2/valid.txt" "${EVAL_ROOT}/wikitext-valid/valid.txt"
cp "${ROOT}/.dataset-downloads/wikitext-2/test.txt" "${EVAL_ROOT}/wikitext-test/test.txt"

echo "Downloading GSM8K JSONL (kept separate for a later instruction-tuning stage)..."
curl --fail --location --retry 3 \
  "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl" \
  --output "${INSTRUCTION_ROOT}/train.jsonl"
curl --fail --location --retry 3 \
  "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl" \
  --output "${EVAL_ROOT}/gsm8k/test.jsonl"

if ! find "${TRAIN_ROOT}" -type f -name '*.txt' -size +0c -print -quit | grep -q .; then
  echo "No non-empty WikiText pretraining files were downloaded." >&2
  exit 1
fi

echo
echo "Datasets are ready."
echo "Language pretraining: ${TRAIN_ROOT}"
echo "Validation:          ${EVAL_ROOT}/wikitext-valid"
echo "Test:                ${EVAL_ROOT}/wikitext-test (held out from checkpoint selection)"
echo "Instruction data:    ${INSTRUCTION_ROOT} (not used in pretraining)"
echo "Next:"
echo "dotnet run --project cli/Zune.Cli -- train --data datasets/pretraining --validation-data datasets-evaluation/wikitext-valid"
