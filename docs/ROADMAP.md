# Roadmap

## Phase 0 — Project foundation
- [x] Establish the Zune project, MIT application license, and local/self-hosted direction.
- [x] Choose C#/.NET for the model runtime and Rust for the desktop GUI.
- [x] Add the initial C# tokenizer and JSON-RPC core host.
- [x] Add the Rust desktop application shell.
- [ ] Add automated .NET and Rust CI builds.

## Phase 1 — First C# model
- [ ] Validate the tensor/autograd backend and supported GPU runtimes.
- [ ] Implement model configuration, embeddings, causal attention, Transformer blocks, and output projection in C#.
- [ ] Implement next-token training, validation, and checkpoint saving.
- [ ] Implement checkpoint loading and autoregressive generation.
- [ ] Port tokenizer/model tests and add numerical sanity checks.
- [ ] Run a tiny reproducible training experiment on a legally sourced corpus.

## Phase 2 — First usable Zune desktop app
- [ ] Connect the Rust GUI to the C# core process.
- [ ] Add model discovery, loading, and download management for Zune models only.
- [ ] Add streaming chat generation and conversation history.
- [ ] Add settings and configurable assistant personality.
- [ ] Package Linux and Windows builds.

## Phase 3 — CLI and self-hosting
- [ ] Add a real compiled CLI using the same C# core libraries.
- [ ] Add a self-hosted server mode.
- [ ] Add authentication, permissions, and resource limits.
- [ ] Document remote access and secure deployment.

## Phase 4 — Training and model quality
- [ ] Build a robust held-out evaluation suite.
- [ ] Add data deduplication, experiment tracking, and reproducibility reports.
- [ ] Explore larger context windows, efficient attention, and GPU optimization.
- [ ] Publish model cards, dataset provenance, and benchmark results.

## Phase 5 — Advanced capabilities
- [ ] Design opt-in, inspectable memory.
- [ ] Add tool interfaces and per-tool permissions.
- [ ] Explore multimodal capabilities after text generation is reliable.
- [ ] Establish a private distribution workflow for trusted experimental builds.
