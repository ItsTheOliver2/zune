# Zune

An open-source AI assistant and original language-model project.

Zune is built around its own model family. The official Zune app will load Zune models only, with local execution and self-hosted deployment as first-class options.

## Technology

- **Model and runtime:** C# / .NET 10
- **Desktop GUI:** Rust
- **Initial local protocol:** line-oriented JSON-RPC between the GUI and core process
- **License:** MIT for Zune application source; model weights, datasets, and dependencies may have separate terms

## Repository layout

- `core/` — C# tokenizer, model, training, inference, and process host.
- `gui/zune-desktop/` — Rust desktop application.
- `cli/` — future compiled command-line client.
- `models/` — model metadata and local model assets (large weights are not committed).
- `docs/` — architecture decisions, roadmap, and developer setup.

## Status

The C# foundation has started: a reversible UTF-8 byte tokenizer and a small JSON-RPC core host are being added, alongside the Rust desktop shell. The original Python/PyTorch model is retained on its prototype branch as a research reference; it is not the target runtime.

No production-ready model or stable API is available yet. See [the roadmap](docs/ROADMAP.md) and [development setup](docs/DEVELOPMENT.md).

## License

The Zune application and source code are licensed under the MIT License. Model weights, training datasets, and third-party dependencies may have separate licenses; check their individual terms before use or redistribution.
