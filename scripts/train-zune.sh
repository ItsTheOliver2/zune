#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${ROOT}/datasets"
TRAIN_ROOT="${DATA_ROOT}/train"
EVAL_ROOT="${ROOT}/datasets-evaluation"
DOWNLOADS="${ROOT}/.dataset-downloads"

command -v curl >/dev/null || { echo "curl is required." >&2; exit 1; }
command -v unzip >/dev/null || { echo "unzip is required." >&2; exit 1; }

mkdir -p "${TRAIN_ROOT}/wikitext-2" "${TRAIN_ROOT}/gsm8k" "${EVAL_ROOT}/gsm8k" "${DOWNLOADS}"

echo "Downloading WikiText-2 (raw-v1)..."
WIKITEXT_ZIP="${DOWNLOADS}/wikitext-2-raw-v1.zip"
curl --fail --location --retry 3 \
  "https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-2-raw-v1.zip" \
  --output "${WIKITEXT_ZIP}"
unzip -oq "${WIKITEXT_ZIP}" -d "${DOWNLOADS}/wikitext"
cp "${DOWNLOADS}/wikitext/wikitext-2-raw/wiki.train.raw" "${TRAIN_ROOT}/wikitext-2/train.txt"
cp "${DOWNLOADS}/wikitext/wikitext-2-raw/wiki.valid.raw" "${EVAL_ROOT}/wikitext-valid.txt"
cp "${DOWNLOADS}/wikitext/wikitext-2-raw/wiki.test.raw" "${EVAL_ROOT}/wikitext-test.txt"

echo "Downloading GSM8K JSONL..."
curl --fail --location --retry 3 \
  "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl" \
  --output "${TRAIN_ROOT}/gsm8k/train.jsonl"
curl --fail --location --retry 3 \
  "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl" \
  --output "${EVAL_ROOT}/gsm8k/test.jsonl"

echo
echo "Datasets are ready."
echo "Training:   ${TRAIN_ROOT}"
echo "Evaluation: ${EVAL_ROOT} (not included in training)"
echo "Next: dotnet run --project cli/Zune.Cli -- train --data datasets/train"
