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

This is a data-loading foundation, not the training loop. Sequence packing, batching, next-token labels, loss calculation, and optimizer steps will be added separately.
