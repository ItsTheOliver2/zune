# Roadmap

## Phase 0 — Foundation
- [x] Establish project name, hybrid direction, neutral configurable personality, and MIT code license.
- [x] Create the initial repository documentation and configuration.
- [ ] Add contribution guidelines and issue templates.

## Phase 1 — First usable assistant
- [ ] Define core conversation and inference-provider interfaces.
- [ ] Build a minimal API.
- [ ] Connect one existing open-weight model through a local runtime.
- [ ] Add a minimal chat client.
- [ ] Add tests and setup documentation.

## Phase 2 — Zune model prototype
- [ ] Select tokenizer design and establish a training-data policy.
- [ ] Implement a small decoder-only Transformer in PyTorch.
- [ ] Add training, checkpointing, and evaluation scripts.
- [ ] Publish reproducible experiment notes.

## Phase 3 — Hybrid deployment
- [ ] Add self-hosted remote inference.
- [ ] Add authentication and permission boundaries.
- [ ] Document container deployment.
- [ ] Add client configuration for local vs remote runtimes.

## Phase 4 — Memory and tools
- [ ] Design opt-in, inspectable memory.
- [ ] Add a tool interface and per-tool permissions.
- [ ] Add import/export and deletion controls.
