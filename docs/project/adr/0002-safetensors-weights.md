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
- The model compared is the exported one, with BatchNorm folded. The limit is `1e-6 * max(1, |value|)` for each value, no looser (owner, 2026-12-22), except where log-mel, the input of the model ([0010](0010-signal-representation.md)), needs another. An absolute `1e-6` cannot hold for large values: from 16 to 32 one float32 step is `1.9e-6`.
- With log-mel, parity is checked in parts, so that an error can be traced to one of them (owner, 2026-12-23):

  | Part | Input | Limit | Measured |
  | --- | --- | --- | --- |
  | Mel energies | audio | `1e-6` of the largest band of the frame | `6.5e-7` |
  | Logarithm | PyTorch's mel energies | `1e-6 * max(1, \|value\|)` | `1.4e-7` |
  | Each later layer | PyTorch's log-mel | `5e-5 * max(1, \|value\|)` | `3.9e-5` |
  | End probability | PyTorch's log-mel | `1e-5` | `7.8e-6` |
  | End probability, whole path | audio with speech | `2e-4` | `1.0e-4` |

  Pure tones go through the whole path as well; their difference is reported, without a limit.
- The smoke fixture is the committed test file `inferencing/fixtures/smoke/linear.safetensors`.

Golden vectors check parity with PyTorch. Golden checksums check bitwise determinism across tiers and machines ([0026](0026-engine-determinism-and-kernel-tiers.md)).

Why log-mel needs its own limits: rounding in the FFT is relative to the loudest part of a frame, and the logarithm magnifies it in the quiet bands. Two correct float32 versions of the whole path therefore differ by more than `1e-6` at the end probability in 5.8 to 6.1 % of the frames of the validation clips, and by up to `1.7e-2` on full-scale tones.

The column "Measured" is the largest difference between correct versions of the forward pass on the three log-mel models trained on Medium with 50,000 steps (2026-12-23): PyTorch in float32 against float64, against a second front end (another FFT, another order of the sums) and against convolutions with one chain of sums per output. The logarithm was measured on one of the models, which share it. The signals are 300 validation clips, as they are and at -40 dB, noise, tones and silence. The whole path is stated for the clips.

## Consequences

- Loading a weight file never executes code.
- Tensor names are part of the contract between training and inference.
- A change that moves outputs beyond these limits fails the parity check, and parity tests must pass before any change to the model or the engine is done.

## Open questions

- Which naming scheme do the tensors follow? Proposal: the names of the PyTorch module after folding, listed with shapes and meaning in the [model weights spec](../spec/model-weights.md).
