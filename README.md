# Zune

An open-source hybrid AI assistant and model project.

Zune is designed to run locally or on self-hosted cloud infrastructure. The assistant application and language model are separate, interoperable components.

## Principles

- **Open source:** application source code is licensed under MIT.
- **Hybrid deployment:** local execution and self-hosted remote inference.
- **Model flexibility:** support existing open-weight models while developing Zune's own model.
- **User-configurable behavior:** neutral defaults; users control tone, instructions, and preferences.
- **Privacy and control:** conversation data and memory remain under the operator's control.

## Architecture

- core/ — conversation orchestration, memory, tools, and permissions.
- model/ — model architecture, tokenizer, training, and evaluation.
- inference/ — local and remote model runtime adapters.
- backend/ — API and persistence.
- frontend/ — web, desktop, and mobile clients.
- deployment/ — container and deployment configuration.
- docs/ — architecture decisions and project documentation.

## Status

The original Zune Model 0.1 prototype is implemented: a byte-level tokenizer, a small PyTorch decoder-only Transformer, a training loop, checkpoint saving, and text generation. It is an experimental baseline, not a production or general-purpose chat model. See [docs/MODEL.md](docs/MODEL.md) for setup and limitations.

## License

The Zune application and source code are licensed under the MIT License. Model weights, datasets, and third-party dependencies may have separate licenses; check their individual terms before use or redistribution.
