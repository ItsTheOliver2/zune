# Zune architecture

## Product boundary

Zune is an assistant application built around Zune model releases. The official Zune app loads Zune models only; it is not a multi-provider frontend for third-party AI services.

The project supports two deployment shapes:

- **Local:** the Rust desktop app and C# model runtime run on the user's machine.
- **Self-hosted:** the same C# core libraries run in a service controlled by the operator, with authenticated clients connecting remotely.

Private experimental model builds may be distributed separately to trusted testers. Their distribution and access controls are separate from the public model release process.

## Components

- `core/Zune.Core` — process host, protocol, and future conversation orchestration.
- `core/Zune.Model` — model architecture, training, checkpoints, and generation.
- `core/Zune.Tokenizer` — tokenization and detokenization.
- `core/Zune.Training` — training and evaluation workflows.
- `gui/zune-desktop` — Rust desktop application.
- `cli/Zune.Cli` — future command-line client.
- `server/` — future self-hosted service using the same core libraries.
- `docs/` — architecture decisions and developer documentation.

## Process boundary

The GUI must not contain model implementation details. It communicates with the C# core through a versioned protocol. The initial local transport is newline-delimited JSON-RPC over standard input/output, with the Rust app responsible for launching and supervising the core process.

This separation lets the CLI and future server reuse the same model runtime without embedding a second implementation.

## Model implementation

The original model is being reimplemented in C# on .NET 10. TorchSharp/LibTorch is the leading tensor and automatic-differentiation candidate, pending validation of its API stability, runtime packaging, and GPU support. The earlier Python implementation is retained as a research prototype, not the target production runtime.

The first architecture will remain a small decoder-only Transformer trained with next-token prediction. Model quality claims must be supported by held-out evaluations and reproducible benchmarks.

## Personality and safety

The default assistant personality is neutral and user-configurable. Different Zune model releases may have different documented behavior and intended audiences. Experimental releases must not silently change the behavior or safety configuration of the public release.

## Privacy and deployment

Local deployment keeps inference and conversation data on the user's device by default. A self-hosted deployment must clearly identify where prompts, outputs, logs, and optional memory are processed and stored. Telemetry is opt-in.

## Licensing

The application source is MIT-licensed. Model weights, training datasets, and third-party components require separate license review; the repository license does not override their terms.
