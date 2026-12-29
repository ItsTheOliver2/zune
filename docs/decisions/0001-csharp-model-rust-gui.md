# ADR 0001: C# model runtime and Rust desktop GUI

- Status: Accepted
- Date: 2026-12-29

## Decision

The original Zune model implementation and runtime will be written in C# on .NET 10. The desktop GUI will be written in Rust.

The GUI and model runtime are separate processes. They communicate through a versioned, line-oriented JSON-RPC protocol over standard input/output for the initial local implementation. This can later be replaced or supplemented by named pipes, Unix domain sockets, or a network transport without coupling the GUI to model internals.

The application will load and use Zune model releases only. It will not act as a generic client for third-party model providers.

## Initial implementation order

1. C# tokenizer and core process protocol.
2. C# model architecture and training implementation.
3. Checkpoint loading and text generation.
4. Rust desktop chat interface connected to the core process.
5. CLI and self-hosted server entry points using the same core libraries.

## Compute backend

TorchSharp with LibTorch is the leading candidate for tensor operations and automatic differentiation. It is not yet locked as a dependency: its API is still pre-1.0, so we will validate supported .NET versions, native runtime packages, GPU options, and reproducible builds before making it part of the model project.

## Licensing

The Zune application code remains MIT-licensed. Every dependency and model artifact must be reviewed under its own license.
