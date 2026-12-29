# Architecture decisions

## 0001 — Hybrid assistant and model
**Status:** Accepted

Zune combines a user-facing assistant application with a separately developed language model. The assistant can use existing model backends while Zune's own model is developed.

## 0002 — Local and cloud deployment
**Status:** Accepted

Zune supports local execution and self-hosted remote execution. Local operation is a first-class deployment mode.

## 0003 — Neutral, user-configurable personality
**Status:** Accepted

Zune has neutral defaults. Users can configure tone, behavior, and instructions rather than being locked into one personality.

## 0004 — MIT license for application code
**Status:** Accepted

The repository's application and source code use the MIT License. Model weights, datasets, and third-party dependencies may have separate licenses and must be reviewed individually.
