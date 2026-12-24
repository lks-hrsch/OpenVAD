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
- The model compared is the exported one, with BatchNorm folded. The limit is `1e-6 * max(1, |value|)` for each value, no looser (owner, 2026-12-22), except where log-mel, the input of the model ([0010](0010-signal-representation.md)), needs another. The variants `log_stft` and `pcen`, which are not ported, have no limit. An absolute `1e-6` cannot hold for large values: from 16 to 32 one float32 step is `1.9e-6`.
- The `stft` magnitude is scaled by 1/16, which keeps it within that limit (owner, 2026-12-22).
- With log-mel, parity is checked in parts, so that an error can be traced to one of them (owner, 2026-12-23). The logarithm keeps the limit above.

  | Part | Input | Limit | Measured |
  | --- | --- | --- | --- |
  | Mel energies | audio | `1e-6` of the largest band of the frame | `6.5e-7` |
  | Logarithm | PyTorch's mel energies | `1e-6 * max(1, \|value\|)` | `1.4e-7` |
  | First convolution | PyTorch's log-mel | `2e-5 * max(1, \|value\|)` | `1.2e-5` |
  | Each later layer, up to the end probability | PyTorch's input of the layer and, for a recurrence, PyTorch's state before each frame | `5e-6 * max(1, \|value\|)` | `3.0e-6` |
  | End probability, whole path | audio with speech | `2e-4` | `1.5e-4` |

  Pure tones go through the whole path as well; their difference is reported, without a limit. No test applies these limits yet: they come with the engine's front end and layers, which are not written.
- The smoke fixture is the committed test file `inferencing/fixtures/smoke/linear.safetensors`.

Golden vectors check parity with PyTorch. Golden checksums check bitwise determinism across tiers and machines ([0026](0026-engine-determinism-and-kernel-tiers.md)).

Why log-mel needs its own limits: rounding in the FFT is relative to the loudest part of a frame, and the logarithm magnifies it in the quiet bands. Two correct float32 versions of the whole path therefore differ by more than `1e-6` at the end probability in 5.8 to 6.1 % of the frames of the validation clips, and by up to `1.7e-2` on full-scale tones. The first convolution sums large inputs that cancel.

Why each layer is checked alone: the GRU carries rounding from frame to frame. From the same log-mel, the layers run one after the other in float32 and in float64 differ by up to `4.1e-4` at the logit and `1.0e-4` at the end probability within a 20-minute recording. A limit wide enough for that would hide an error in a single layer.

The column "Measured" is the largest difference between correct versions of the forward pass on the three log-mel models trained on Medium with 50,000 steps (2026-12-23). PyTorch's `forward` in float32 is compared with float64 and with a second float32 version: another FFT, another order of the sums, and its own GRU, tanh and sigmoid. The logarithm was measured on one of the models, which share it.

- Every part: 300 validation clips, as they are and at -40 dB, noise, tones and silence. The whole path is stated for speech.
- The layers and the whole path: two 20-minute recordings of AMI.
- The first convolution, float32 against float64: 2,000 more clips, as they are and at -40 dB (the `1.2e-5`).
- The whole path, with the second front end before PyTorch's layers: the same 2,000 clips as they are (the `1.5e-4`). With every part from the second version it is at most `1.0e-4`, on 500 clips and one of the recordings.

One stride at a time (`step`), PyTorch differs from its own `forward` by up to `1.7e-5` at the end probability within 4 minutes of one AMI recording.

## Consequences

- Loading a weight file never executes code.
- Tensor names are part of the contract between training and inference.
- A change that moves outputs beyond these limits fails the parity check, and parity tests must pass before any change to the model or the engine is done.

## Open questions

- Which naming scheme do the tensors follow? Proposal: the names of the PyTorch module after folding, listed with shapes and meaning in the [model weights spec](../spec/model-weights.md).
