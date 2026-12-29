# Zune training

This project contains Zune's local data pipeline, next-token pretraining loop, and held-out validation.

## The first curriculum: language pretraining

Start with WikiText-2 only. It is a general-language corpus, so it is a more appropriate first lesson than mixing in question/answer math records. GSM8K is downloaded into a separate instruction-data directory and is reserved for a later supervised fine-tuning stage; it is not included in this pretraining run.

The current model is deliberately a small from-scratch baseline: a byte-level tokenizer, a 2-layer decoder-only Transformer, and a 128-dimensional embedding. It is useful for validating the pipeline, not for producing assistant-quality conversation. Do not interpret a few thousand steps as a finished language model.

## Dataset layout

The downloader creates separate locations:

- `datasets/pretraining/wikitext-2/train.txt`: training data only.
- `datasets-evaluation/wikitext-valid/valid.txt`: validation data used to compare checkpoints.
- `datasets-evaluation/wikitext-test/test.txt`: held-out test data; do not use it to select checkpoints.
- `datasets-instruction/gsm8k/train.jsonl`: reserved for a later instruction-tuning stage.
- `datasets-evaluation/gsm8k/test.jsonl`: held-out math evaluation data.

Supported files are plain text (.txt), where each non-empty line is a document, and JSON Lines (.jsonl), where records contain `text` or `content`, or `question` and `answer`. Files are read lazily and discovered recursively in ordinal path order. Documents are tokenized with BOS/EOS boundaries.

## Train and validate

From the repository root:

```bash
./scripts/train-zune.sh

dotnet run --project cli/Zune.Cli -- train \
  --data datasets/pretraining \
  --validation-data datasets-evaluation/wikitext-valid \
  --output models/zune.dat \
  --epochs 5 \
  --max-steps 5000
```

The defaults remain conservative: one epoch, sequence length 128, batch size 4, and a 1,000-step cap. Increase the step budget gradually and watch both losses. Training loss should generally trend down; validation loss should also improve. If training loss keeps falling while validation loss rises, Zune is overfitting. The trainer evaluates after each epoch and saves the checkpoint with the lowest validation loss. Without `--validation-data`, it saves the final model instead.

The test split is deliberately not used for checkpoint selection. Use it only for a final evaluation after choosing the model.

## Pipeline details

- The loader streams local TXT and JSONL files.
- The sequence packer makes shifted next-token windows of length L from L+1 tokens.
- The batcher groups windows into [batch, sequence] arrays.
- The trainer uses cross-entropy loss and AdamW.
- Validation runs in evaluation mode without gradient updates and reports token-weighted average cross-entropy loss.

WikiText-2 originates from the Salesforce WikiText dataset. Preserve its attribution and applicable CC BY-SA licensing terms when redistributing the data. The downloader uses the static mirror `https://cosmo.zip/pub/datasets/wikitext-2-raw/`.

## Checkpoints and current limitations

A checkpoint consists of `zune.dat` weights and `zune.dat.json` architecture configuration. Optimizer state is not saved, so this is not yet an exact training-resume checkpoint.

Still to come:

- A subword tokenizer (byte-level tokens make language learning inefficient).
- Dataset shuffling and reproducible train/validation metrics.
- Optimizer-state resume and learning-rate scheduling.
- Larger model configurations and GPU/CUDA support.
- Instruction fine-tuning on a curated, licensed question/answer dataset.
- Sampling controls and better chat behavior.

## Tests

```bash
dotnet test model/tests/Zune.Training.Tests/Zune.Training.Tests.csproj
```
