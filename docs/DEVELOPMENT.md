# Development setup

## Prerequisites

- .NET 10 SDK
- Rust stable toolchain and Cargo
- A C#- and Rust-capable editor

## Build the C# core

From the repository root:

    dotnet build core/Zune.Core/Zune.Core.csproj

Run the core process:

    dotnet run --project core/Zune.Core/Zune.Core.csproj

The process reads one JSON request per line from standard input and writes one JSON response per line to standard output. The initial methods are `core.ping`, `model.info`, `tokenizer.encode`, and `tokenizer.decode`.

Example request:

    {"jsonrpc":"2.0","id":1,"method":"core.ping"}

## Build the Rust desktop shell

    cd gui/zune-desktop
    cargo run

The GUI is currently a visual shell. It does not connect to the C# process yet.

## Current scope

The C# byte tokenizer and basic core protocol are the first implementation slice. The model architecture, training, checkpoint format, and GUI-to-core transport are still under development.
