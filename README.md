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

- `core/` — conversation orchestration, memory, tools, and permissions.
- `model/` — model architecture, tokenizer, training, and evaluation.
- `inference/` — local and remote model runtime adapters.
- `backend/` — API and persistence.
- `frontend/` — web, desktop, and mobile clients.
- `deployment/` — container and deployment configuration.
- `docs/` — architecture decisions and project documentation.

## Status

Early planning and foundation stage. No production model or stable API is available yet.

## License

The Zune application and source code are licensed under the MIT License. Model weights, datasets, and third-party dependencies may have separate licenses; check their individual terms before use or redistribution.
