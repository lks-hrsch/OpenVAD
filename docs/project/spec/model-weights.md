# Model weights spec

The weights file that carries the trained model from PyTorch to the Rust engine ([ADR 0002](../adr/0002-safetensors-weights.md)).
`save_weights` in `inferencing/openvad/src/openvad/weights.py` writes it and `load_weights` reads it back into PyTorch.
The tensor names are a proposal until the owner accepts them.

## File

- One safetensors file with exactly the tensors of its backbone below, all float32 and row-major: about 348 kB for the default (`stft`, `gru`), 180 kB to 381 kB over the variants.
- Batch normalisation is folded into the convolutions, so the file has no tensor for it. That gives each convolution a bias, which the training module does not have.
- The metadata (`__metadata__`) has exactly these keys, with text values:

| Key | Value | Meaning |
|---|---|---|
| `format_version` | `1` | the version of this format; any change to the names, shapes or meaning below raises it |
| `window` | `512` | the analysis window in samples |
| `stride` | `256` | the samples per output |
| `sample_rate` | `16000` | the rate of the input in Hz |
| `representation` | `stft`, `log_stft`, `log_mel` or `pcen` | the input of the first convolution |
| `backbone` | `conv`, `gru` or `lstm` | the layers, see below |

- A reader rejects a missing, extra or wrongly shaped tensor, a tensor that is not float32, and other metadata.
- Equal weights give identical bytes: the header is JSON with sorted keys, because the safetensors library writes metadata in random order.

## Tensors

`B` is the number of input values per frame: 257 for `stft` and `log_stft`, 40 for `log_mel` and `pcen`.
The convolutions of `gru` and `lstm` are `conv1` and `conv2`, those of `conv` are `conv1` to `conv4`.

| Name | Shape | Backbone | Meaning |
|---|---|---|---|
| `pcen.log_s`, `pcen.log_alpha`, `pcen.log_delta`, `pcen.log_root` | 40 each | all, `pcen` only | the natural logarithms of the PCEN parameters `s`, `alpha`, `delta` and `r` of each mel band |
| `conv1.conv.weight` | 64, `B`, 3 | all | first convolution: output channel, input value, frame (oldest first) |
| `conv1.conv.bias` | 64 | all | its bias |
| `conv<n>.conv.weight` | 64, 64, 3 | all | further convolutions: output channel, input channel, frame (oldest first) |
| `conv<n>.conv.bias` | 64 | all | their biases |
| `gru.weight_ih_l0` | 192, 64 | `gru` | input weights: rows 0 to 63 reset gate, 64 to 127 update gate, 128 to 191 candidate |
| `gru.weight_hh_l0` | 192, 64 | `gru` | state weights, rows as above |
| `gru.bias_ih_l0` | 192 | `gru` | input bias, entries as the rows above |
| `gru.bias_hh_l0` | 192 | `gru` | state bias, entries as the rows above |
| `lstm.weight_ih_l0` | 256, 64 | `lstm` | input weights: rows 0 to 63 input gate, 64 to 127 forget gate, 128 to 191 candidate, 192 to 255 output gate |
| `lstm.weight_hh_l0` | 256, 64 | `lstm` | state weights, rows as above |
| `lstm.bias_ih_l0` | 256 | `lstm` | input bias, entries as the rows above |
| `lstm.bias_hh_l0` | 256 | `lstm` | state bias, entries as the rows above |
| `head.weight` | 1, 64 | all | output layer |
| `head.bias` | 1 | all | its bias |

The names are those of the PyTorch module after folding (`inferencing/openvad/src/openvad/model.py`).

## Forward pass

One stride of 256 new samples gives one logit.
The stream starts after silence: the samples before it are zeros, the first convolution's context holds the input values of silence (0 for `stft` and `pcen`, `ln(1e-10)` for the two logarithms), and every other state is zero.
The smoother of `pcen` is the exception: it has no value yet and takes the energy of the first frame.

1. Frame: the last 256 samples of the stream before this stride, then the new 256, times the periodic Hann window `0.5 - 0.5 cos(2 pi n / 512)`. The window is not in the file.
   The window is evaluated in float64 and rounded once to float32.
2. `x`, the input values of this frame, from the frame's discrete Fourier transform `X`:
   - `stft`: `|X| / 16` of the 257 bins, without compression (owner, 2026-12-22, [ADR 0002](../adr/0002-safetensors-weights.md)).
   - `log_stft`: `ln(Re(X)^2 + Im(X)^2 + 1e-10)` of the 257 bins.
   - `log_mel`: `ln(M p + 1e-10)` with `p = Re(X)^2 + Im(X)^2` and the 40 x 257 mel bank `M` below.
   - `pcen`: per-channel energy normalisation of the energies `F = 2^-16 M p` (the power over the squared sum of the window), per band with `s`, `alpha`, `delta` and `r` as `exp` of the tensors above:
     - `m = (1 - s) m + s F`, with the state `m` of the band; before the first frame of a stream `m = F` of that frame.
     - `x = (F / (1e-12 + m)^alpha + delta)^(1/r) - delta^(1/r)`.
     - The limits `s <= 1`, `alpha <= 1` and `r >= 1` hold in the file: training projects onto them after every step, the forward pass does not clamp.
3. For each convolution in turn, with its dilation `d` (`gru` and `lstm`: 1, 1; `conv`: 1, 2, 4, 8):
   `y[o] = max(0, bias[o] + sum over i, k of weight[o, i, k] * x[i, k])`, where `k = 0, 1, 2` are the inputs of this convolution `2d` and `d` strides back and the current one.
4. Recurrence, if the backbone has one. `Wi`, `bi`, `Wh` and `bh` are the rows of the input and state tensors that belong to each gate; `*` is elementwise.
   - `gru`, with the state `h`:
     - `r = sigmoid(Wi_r x + bi_r + Wh_r h + bh_r)`
     - `z = sigmoid(Wi_z x + bi_z + Wh_z h + bh_z)`
     - `n = tanh(Wi_n x + bi_n + r * (Wh_n h + bh_n))`
     - `h = (1 - z) * n + z * h`
   - `lstm`, with the states `h` and `c`:
     - `i`, `f`, `o` `= sigmoid(Wi x + bi + Wh h + bh)` with the rows of each
     - `g = tanh(Wi_g x + bi_g + Wh_g h + bh_g)`
     - `c = f * c + i * g`
     - `h = o * tanh(c)`
5. The logit is `head.weight v + head.bias`, where `v` is `h`, or the last convolution's output for `conv`. The speech probability is its sigmoid.

## Mel bank

40 triangles of height 1, equally wide on the HTK mel scale from 0 to 8 kHz. It is not in the file.
The floor `1e-10` of the logarithms is the float32 nearest to it, added in float32.

- `top = 2595 log10(1 + 8000 / 700)`; mel point `m_j = j * top / 41` for `j = 0 .. 40`, and `m_41 = top` exactly.
- Corner `c_j = 700 (10^(m_j / 2595) - 1)` Hz; bin `b` lies at `f_b = 31.25 b` Hz, `b = 0 .. 256`.
- `M[n, b] = max(0, min((f_b - c_n) / (c_{n+1} - c_n), (c_{n+2} - f_b) / (c_{n+2} - c_{n+1})))`.
- Evaluated in float64 and rounded to float32 once. `M[39, 256]` is defined as 0: in float64 the last bit of a `pow` would leave about `3.5e-15` there.

## Folding

With the batch normalisation tensors `norm.weight`, `norm.bias`, `norm.running_mean` and `norm.running_var`, per output channel:

- `scale = norm.weight / sqrt(norm.running_var + 1e-5)`
- `conv.weight = conv.weight * scale`
- `conv.bias = norm.bias - norm.running_mean * scale`

It is computed in float64 and rounded to float32 once.
