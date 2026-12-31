# Zune Model 0.1

Zune 0.1 is the first original, trainable language-model implementation in this repository. It is a small decoder-only Transformer written in PyTorch. It predicts the next UTF-8 byte; it is an experimental foundation, not a capable general-purpose assistant.

## Design

- Tokenizer: reversible UTF-8 byte encoding with three reserved IDs; vocabulary size 259.
- Network: token and learned position embeddings, pre-normalized causal self-attention blocks, GELU feed-forward layers, final normalization, and tied input/output embeddings.
- Objective: next-token cross-entropy.
- Runtime: CUDA when available, otherwise CPU.
- Checkpoints store model configuration, weights, step, tokenizer version, and seed. Keep datasets and checkpoints out of Git.

The attention uses PyTorch scaled dot-product attention with a causal mask. See the [official API documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).

## Install

From the repository root, install the model and development extras:

    python -m pip install -e '.[model,dev]'

## Data

Create a UTF-8 plain-text corpus you have the right to use. Keep datasets out of Git and follow source licenses and privacy requirements. For the first experiment, put text in datasets/train.txt. The trainer makes a simple sequential 90/10 train/validation split; serious experiments should use a deduplicated corpus and a separate held-out validation set.

## Train

    python -m model.zune_model.train --data datasets/train.txt --steps 5000

Options include --block-size, --batch-size, --layers, --heads, --embedding-size, --learning-rate, and --output. Reduce these values if memory is limited.

## Generate

    python -m model.zune_model.generate --checkpoint checkpoints/zune-0.1.pt --prompt "Once upon a time" --tokens 120

A checkpoint must be trained first. Randomly initialized weights are not expected to produce meaningful text.

## Limitations

- Byte-level tokens are simple but create longer sequences than subword tokenization.
- No instruction tuning, chat template, retrieval, tool use, or safety alignment is included.
- A tiny corpus will overfit and may reproduce its contents.
- Low validation loss on one corpus does not establish broad language ability.
- This version prioritizes a transparent, runnable training loop over speed or state-of-the-art quality.
