# Zune model

Zune's first model is a decoder-only Transformer implemented in C# with TorchSharp.

## Current architecture

- UTF-8 byte-level tokenizer with a 259-token vocabulary.
- Learned token and position embeddings.
- Pre-normalized Transformer decoder blocks.
- Multi-head causal self-attention (future positions are masked).
- Position-wise feed-forward network with residual connections.
- Vocabulary projection producing next-token logits.

The initial defaults are intentionally small: 128 embedding dimensions, 4 attention heads, 2 decoder blocks, and a 512-token context window. These are development defaults, not a claim about final model quality.

## Build and test

```bash
dotnet test model/tests/Zune.Model.Tests/Zune.Model.Tests.csproj
```

## Current limitations

This is the model's forward-pass foundation. It has random initial weights and cannot produce useful language until trained. Training, checkpoint serialization/loading, sampling/generation, and CLI integration are the next stages. The initial runtime targets CPU through TorchSharp's bundled LibTorch package.
