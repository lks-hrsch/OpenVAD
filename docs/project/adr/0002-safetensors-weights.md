# 0002: safetensors weights and PyTorch parity

Status: Accepted (2026-10-30)

## Context

Weights trained in PyTorch must reach the Rust engine and the PyO3 bindings.
pickle can run code on load; safetensors cannot, and its header format is trivial.
The engine is hand-written ([0001](0001-no-onnx-in-engine.md)), so every layer needs a check against PyTorch.

## Decision

- Weights move from PyTorch to Rust only as safetensors files, never pickle.
- Tensor names are documented, and BatchNorm is folded before export.
- Parity is first-class. Golden vectors exported from PyTorch (inputs, outputs and per-layer activations) are checked against the Rust engine and the bindings per layer, offline and streaming.
- The model compared is the exported one, with BatchNorm folded. Each value of each layer is within `1e-6 * max(1, |value|)` of it, no looser (owner, 2026-12-22). An absolute `1e-6` cannot hold for large values: from 16 to 32 one float32 step is `1.9e-6`.
- The smoke fixture is the committed test file `inferencing/fixtures/smoke/linear.safetensors`.

Golden vectors check parity with PyTorch. Golden checksums check bitwise determinism across tiers and machines ([0026](0026-engine-determinism-and-kernel-tiers.md)).

## Consequences

- Loading a weight file never executes code.
- Tensor names are part of the contract between training and inference.
- A change that moves outputs beyond that limit fails the parity check, and parity tests must pass before any change to the model or the engine is done.

## Open questions

- Which naming scheme do the tensors follow? Proposal: the names of the PyTorch module after folding, listed with shapes and meaning in the [model weights spec](../spec/model-weights.md).
- Which limit holds for the logarithmic inputs (`log_stft`, `log_mel`)? The one above cannot (measured 2026-12-22 on random weights):
  - On noise, PyTorch in float32 differs from float64 by up to `4.1e-6` at the input and `4.9e-6` after the first convolution, whose sum of large inputs cancels.
  - On tones it is far worse: FFT rounding of `1e-6` of a frame's peak becomes about `1e-3` in the logarithm of a bin 60 dB down (estimate), and on a full-scale 1 kHz tone float32 and float64 inputs differ by up to 0.2 (`log_stft`) and 0.28 (`log_mel`).
  - `stft`, scaled by 1/16, stays within the limit in both cases.
  - Golden vectors need tones, not only noise.
  - PCEN (`pcen`, same day) holds it on noise, step against forward and folded against unfolded, at every layer. After a silent stretch the first and second convolutions are over it (up to `2.0e-6`; in the `conv` backbone the third too), and on a 1 kHz tone float32 differs from float64 by `5.8e-5` after PCEN, `6.4e-5` after the first convolution and `9.7e-6` at the end output. Which limit holds for `pcen` is open too: the proposal below covers only the logarithms. Its two powers per value need a deterministic power function in the engine ([0026](0026-engine-determinism-and-kernel-tiers.md)).
  - Proposal, for the owner before the port: for the logarithmic inputs, compare the power (or mel energies) before the logarithm relative to the frame's peak, and the end probability at `1e-6`.
