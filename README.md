# OpenVAD

A reproducible, real-time voice activity detector (VAD) for noisy telephone audio.

> 🚧 Work in progress – part of a Master's thesis at TU Dresden
>
> Early development: nothing is usable yet. Code will be published in this repository from the first weeks onwards.

## Motivation

Popular lightweight VADs such as Silero VAD and TEN VAD publish their model weights only. Their architecture, training recipe and training data are not open, which makes them hard to reproduce or build upon.

OpenVAD aims to be fully reproducible: open architecture, open training code, public training data only, and open evaluation. The goal is not to beat Silero VAD. It is to show how far a fully open VAD can go, and why.

OpenVAD is developed as part of the Master's thesis "Reproducible Real-Time Voice Activity Detection under Noisy Telephone Conditions" at TU Dresden.

## Goals

- Streaming, real-time operation, lightweight enough for CPU inference
- Focus on narrowband (8 kHz) and wideband (16 kHz) telephone and voice-call audio in noisy conditions
- Per-frame output: a speech probability
- Training on public datasets only
- A neutral benchmark against existing VADs

## Planned architecture

- **Training and evaluation:** Python
- **Inference:** hand-implemented in Rust, loading the trained weights directly (no ONNX runtime)
- **Python bindings** for the Rust inference engine

## Development setup

Without Nix:

1. Install [rustup](https://rustup.rs) (the toolchain comes from `rust-toolchain.toml`), [uv](https://docs.astral.sh/uv/) and [just](https://just.systems).
2. Clone this repository with a plain `git clone` (not `--recursive`: the Kaldi and MFA submodules under `tools/` are fetched only by `just build-mfa`), then run `just setup`.
3. Install ffmpeg 8.1.3 built with the AMR encoders, which the dataset builder and its codec tests need (the Nix shells provide it): configure it with `--enable-version3 --enable-libopencore-amrnb --enable-libvo-amrwbenc --enable-libopus --enable-libvorbis` among others; the full configure line is in [data/README.md](data/README.md#ffmpeg-for-dataset-construction).
   `just check` fails when a codec or construct test would skip for lack of it; without it `uv run pytest` skips some of these tests and fails the rest.
4. Run `cargo test --workspace` and `uv run pytest`.
5. The thesis builds in the Nix docs shell, see [docs/README.md](docs/README.md).

With Nix: run `direnv allow`, then `just setup` and `just check`.
