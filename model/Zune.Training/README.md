# Zune training data

This project provides the first local dataset-loading layer for Zune. It deliberately has no network or dataset-hosting dependency: download datasets separately, review their terms, and point the loader at the local split directory.

## Supported formats

- Text files (.txt): each non-empty line becomes one training document. This supports the raw WikiText split files.
- JSON Lines (.jsonl): each line must be a JSON object containing either a non-empty text or content string, or both question and answer strings. The latter are combined as a question followed by a worked answer, which supports GSM8K.

Files are discovered recursively and processed in ordinal path order. Blank lines are skipped. Unsupported file extensions are ignored. Malformed or unsupported JSONL records produce an error with the file and line number instead of being silently discarded.

Every document is encoded with the existing byte-level tokenizer and receives BOS and EOS boundary tokens. The loader yields one document at a time; it does not load the complete dataset into memory.

## Suggested local layout

    datasets/
    ├── general-language/
    │   └── wikitext/
    │       ├── train/
    │       └── validation/
    └── mathematics/
        └── gsm8k/
            ├── train/
            └── test/

Use WikiText's training split for language-model training and validation split for validation. Use GSM8K's training split for math training and keep its test split exclusively for evaluation. Preserve the original dataset license and source information alongside each downloaded dataset.

## Example

    using Zune.Tokenizer;
    using Zune.Training;

    var loader = new DatasetLoader(new ByteTokenizer());

    foreach (TrainingDocument document in loader.LoadDirectory(
        "datasets/general-language/wikitext/train"))
    {
        Console.WriteLine($"{document.Text} ({document.TokenIds.Length} tokens)");
    }

## Tests

    dotnet test model/tests/Zune.Training.Tests/Zune.Training.Tests.csproj

## Sequence packing and batching

Use the loader output as the input to the sequence packer:

    var documents = loader.LoadDirectory("datasets/general-language/wikitext/train");
    var sequences = SequencePacker.Pack(documents, sequenceLength: 512);
    var batches = Batcher.CreateBatches(sequences, batchSize: 8);

The packer concatenates document token streams in their input order. BOS/EOS tokens from each document remain in the stream as boundaries. It creates windows of 513 tokens for a sequence length of 512: the first 512 tokens are model inputs and the next 512 are next-token targets. Consecutive windows overlap by one token. A final remainder that cannot form a complete window is discarded.

The batcher groups sequences into [batch, sequence] input and target arrays. It keeps a final partial batch by default; pass dropLastBatch: true when a fixed batch size is required. Both components are lazy and stream their output.

## Current scope

The loader, sequence packer, and batcher prepare data for training. They do not yet calculate model loss, perform optimizer steps, shuffle examples, or save checkpoints.
