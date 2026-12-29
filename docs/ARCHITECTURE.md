# Zune architecture

## Product split

Zune has two major parts:

1. **Zune Assistant** — the user-facing application, conversation orchestration, memory, tools, permissions, and APIs.
2. **Zune Model** — tokenizer, model architecture, training pipeline, evaluation, and model releases.

The assistant must remain useful with third-party model backends while Zune's own model is under development.

## Runtime model

Clients communicate with a stable Zune Core API. Core selects a configured inference provider:

- local runtime on the user's device;
- remote runtime on a server controlled by the user.

The client should not need to know which runtime produced a response.

## Personality and configuration

Default behavior is neutral. Users can configure tone, response style, system instructions, and other preferences. Configuration must be explicit and inspectable.

## Privacy

Memory should be opt-in and user-controlled. Local deployment should keep data local by default. Remote deployment must clearly identify where conversation data is processed and stored.

## Model strategy

Start by integrating existing open-weight models. In parallel, develop Zune's own tokenizer and a small decoder-only Transformer as an educational and experimental baseline. Do not promise competitive general-purpose capability until evaluation supports it.

## Licensing

The application source is MIT-licensed. Model weights, training datasets, and third-party components require separate license review; the repository license does not override their terms.
