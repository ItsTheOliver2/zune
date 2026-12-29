# Zune tokenizer

The first tokenizer is a deliberately simple UTF-8 byte-level tokenizer.

## Vocabulary

| ID | Meaning |
|---:|---|
| 0 | PAD |
| 1 | BOS (beginning of sequence) |
| 2 | EOS (end of sequence) |
| 3–258 | UTF-8 byte values 0–255 |

The vocabulary is fixed at 259 tokens. Every possible UTF-8 byte can be represented, so the tokenizer does not need an external vocabulary file and can encode any Unicode text.

## C# usage

```csharp
using Zune.Tokenizer;

var tokenizer = new ByteTokenizer();
int[] tokens = tokenizer.Encode("Hello, Zune!", addBos: true, addEos: true);
string text = tokenizer.Decode(tokens); // "Hello, Zune!"
```

Special tokens are skipped during normal decoding. Pass `skipSpecialTokens: false` to render them as `<pad>`, `<bos>`, and `<eos>`.

## Trade-offs

This is a foundation tokenizer, not the final efficiency target. Byte-level encoding can use many more tokens than BPE or unigram tokenization for ordinary text. Its advantages are a tiny fixed vocabulary, no tokenizer training step, and complete coverage of UTF-8 input. We can introduce a subword tokenizer in a future model version while keeping this implementation available for compatibility.
