# Zune training

This project contains the local data pipeline and the first next-token training loop for Zune.

## Supported data formats

- Text files (.txt): each non-empty line becomes one training document.
- JSON Lines (.jsonl): each line must be an object containing a non-empty `text` or `content` string, or both `question` and `answer` strings.

Files are discovered recursively in ordinal path order. Documents are tokenized with BOS/EOS boundaries. The loader, sequence packer, and batcher are lazy; the complete dataset is not loaded into memory.

## Training pipeline

```csharp
var tokenizer = new ByteTokenizer();
var loader = new DatasetLoader(tokenizer);
var documents = loader.LoadDirectory("datasets/train");
var sequences = SequencePacker.Pack(documents, sequenceLength: 128);
var batches = Batcher.CreateBatches(sequences, batchSize: 4);
```

The sequence packer concatenates document token streams, preserving BOS/EOS markers. For sequence length L, it creates shifted input/target windows from L+1 tokens. The batcher groups those sequences into [batch, sequence] arrays and keeps the final partial batch by default.

`TrainingRunner` converts each batch to TorchSharp tensors, runs the Transformer, calculates next-token cross-entropy loss, backpropagates gradients, and updates parameters with AdamW. It reports per-step loss and saves model weights plus the matching `ModelConfig`.

## End-to-end workflow

From the repository root:

```bash
./scripts/train-zune.sh
dotnet run --project cli/Zune.Cli -- train --data datasets/train --output models/zune.dat
dotnet run --project cli/Zune.Cli -- generate models/zune.dat "Once upon a time" --tokens 100
dotnet run --project cli/Zune.Cli -- chat --model models/zune.dat
```

The download script fetches the three WikiText-2 raw-v1 text splits from a static file mirror rather than paging through the Hugging Face dataset viewer API. It checks the expected file sizes and verifies the training split's SHA-256 digest. Training data is placed in `datasets/train/`; validation and test files remain in `datasets-evaluation/`, outside the training directory. Do not move evaluation files into the training directory.

WikiText-2 originates from the Salesforce WikiText dataset. Preserve its attribution and applicable CC BY-SA licensing terms when redistributing the data. The downloader's static mirror is `https://cosmo.zip/pub/datasets/wikitext-2-raw/`.

The first run defaults to 1 epoch, sequence length 128, batch size 4, and a 1,000-step cap. Set `--max-steps 0` to remove the step cap. Training uses the TorchSharp CPU backend.

## Checkpoints

A checkpoint is a pair of files:

- `zune.dat`: TorchSharp model weights.
- `zune.dat.json`: model architecture configuration required to reconstruct the model before loading weights.

The optimizer state is not yet saved, so checkpoints are for inference rather than exact training resumption.

## Limitations

- This is a small randomly initialized model trained from scratch, not a pretrained foundation model.
- Byte-level tokens represent UTF-8 bytes, not words or subword units.
- WikiText and GSM8K are currently mixed as ordinary next-token prediction. GSM8K is not yet used for instruction fine-tuning.
- No validation-loss loop, shuffling, CUDA backend, sampling controls, or persistent chat history yet.
- Check dataset licenses and retain source/provenance information when redistributing data.

## Tests

```bash
dotnet test model/tests/Zune.Training.Tests/Zune.Training.Tests.csproj
```
