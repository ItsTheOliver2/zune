# Zune model

The initial model foundation is a decoder-only Transformer implemented in C# with TorchSharp.

## Current foundation

- Zune.Tokenizer: UTF-8 byte-level tokenization with a 259-token vocabulary.
- Zune.Model: model configuration and learned token/position embeddings.
- TorchSharp 0.107.0 with the bundled Linux CPU LibTorch backend.

The first model component maps token IDs shaped [batch, sequence] to vectors shaped [batch, sequence, embedding_dimension]. Learned positional embeddings are added to token embeddings.

## Runtime backend

The initial project uses the CPU backend to establish a portable, reproducible baseline. CUDA support will be added and tested as a separate runtime configuration; the model code should not assume a CUDA device is present.

## Next steps

1. Verify TorchSharp and LibTorch load correctly on supported Linux environments.
2. Add attention and causal masking.
3. Build the decoder block and language-model output head.
4. Add training and checkpoint support after the forward pass is validated.
