# Model weights spec

The weights file that carries the trained model from PyTorch to the Rust engine ([ADR 0002](../adr/0002-safetensors-weights.md)).
`save_weights` in `inferencing/openvad/src/openvad/weights.py` writes it and `load_weights` reads it back into PyTorch.
The tensor names are a proposal until the owner accepts them.

## File

- One safetensors file with exactly the tensors below, all float32 and row-major, about 348 kB.
- Batch normalisation is folded into the convolutions, so the file has no tensor for it. That gives each convolution a bias, which the training module does not have.
- The metadata (`__metadata__`) has exactly these keys, with text values:

| Key | Value | Meaning |
|---|---|---|
| `format_version` | `1` | the version of this format; any change to the names, shapes or meaning below raises it |
| `window` | `512` | the analysis window in samples |
| `stride` | `256` | the samples per output |
| `sample_rate` | `16000` | the rate of the input in Hz |

- A reader rejects a missing, extra or wrongly shaped tensor, a tensor that is not float32, and other metadata.
- Equal weights give identical bytes: the header is JSON with sorted keys, because the safetensors library writes metadata in random order.

## Tensors

| Name | Shape | Meaning |
|---|---|---|
| `conv1.conv.weight` | 64, 257, 3 | first convolution: output channel, frequency bin, frame (oldest first) |
| `conv1.conv.bias` | 64 | its bias |
| `conv2.conv.weight` | 64, 64, 3 | second convolution: output channel, input channel, frame (oldest first) |
| `conv2.conv.bias` | 64 | its bias |
| `gru.weight_ih_l0` | 192, 64 | GRU input weights: rows 0 to 63 reset gate, 64 to 127 update gate, 128 to 191 candidate |
| `gru.weight_hh_l0` | 192, 64 | GRU state weights, rows as above |
| `gru.bias_ih_l0` | 192 | GRU input bias, entries as the rows above |
| `gru.bias_hh_l0` | 192 | GRU state bias, entries as the rows above |
| `head.weight` | 1, 64 | output layer |
| `head.bias` | 1 | its bias |

The names are those of the PyTorch module after folding (`inferencing/openvad/src/openvad/model.py`).

## Forward pass

One stride of 256 new samples gives one logit. Every state starts at zero.

1. Frame: the last 256 samples of the stream before this stride, then the new 256, times the periodic Hann window `0.5 - 0.5 cos(2 pi n / 512)`. The window is not in the file.
   The model evaluates it in float32 (`torch.hann_window`), up to 2e-7 from the exact values. An exact window moves the probability by about 1e-7.
2. `x` is the magnitude of the 257 bins of the frame's discrete Fourier transform, without scaling or compression.
3. For `conv1`, then `conv2`: `y[o] = max(0, bias[o] + sum over i, t of weight[o, i, t] * x[i, t])`, where `t` runs over the last two inputs of this convolution and the current one.
4. GRU with the state `h`. `Wi`, `bi`, `Wh` and `bh` are the rows of the input and state tensors that belong to each gate; `*` is elementwise:
   - `r = sigmoid(Wi_r x + bi_r + Wh_r h + bh_r)`
   - `z = sigmoid(Wi_z x + bi_z + Wh_z h + bh_z)`
   - `n = tanh(Wi_n x + bi_n + r * (Wh_n h + bh_n))`
   - `h = (1 - z) * n + z * h`
5. The logit is `head.weight h + head.bias`, and the speech probability is its sigmoid.

## Folding

With the batch normalisation tensors `norm.weight`, `norm.bias`, `norm.running_mean` and `norm.running_var`, per output channel:

- `scale = norm.weight / sqrt(norm.running_var + 1e-5)`
- `conv.weight = conv.weight * scale`
- `conv.bias = norm.bias - norm.running_mean * scale`

It is computed in float64 and rounded to float32 once.
