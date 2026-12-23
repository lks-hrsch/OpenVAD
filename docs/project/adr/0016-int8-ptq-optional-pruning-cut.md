# 0016: INT8 as the final precision, pruning cut

Status: Accepted (2026-10-30)

## Context

- FP32 is the parity reference ([0002](0002-safetensors-weights.md)).
- INT8 is the relevant format for production: the Xeon Gold 6230 has AVX-512 VNNI. It has no BF16 and no FP16 arithmetic.
- Unstructured sparsity gives the dense Rust GEMV no speed-up.

Measured on 2026-12-23 with the log-mel GRU model (45 k parameters, three seeds of 10,000 steps on Small). AUC is on Small's whole validation clips, the mean of the seeds: the FP32 row has the AUC itself, every other row its change against FP32, where 0.0000 is a change too small for the fourth decimal place. At -40 dB the whole clip, its noise included, is made 40 dB quieter. The INT8 and INT4 rows have one weight scale per row of a matrix. Speed is the network without the front end, per step of 16 ms, on one core of the Ryzen 9 7900X (boost on, governor `powersave`), in a C program with AVX-512 kernels written by hand and built with `-march=znver4`. The INT4 time is from a second run, in which FP32 took 1.12 µs.

| Format | AUC at 0 dB | AUC at -40 dB | Time per step | Weight matrices |
|---|---|---|---|---|
| FP32 | 0.9722 | 0.9674 | 1.13 µs | 174 KiB |
| BF16 | 0.0000 | 0.0000 | 0.61 µs | 87 KiB |
| INT8, one activation scale per frame | 0.0000 | 0.0000 | 0.39 µs | 44 KiB |
| INT8, fixed activation scales | -0.0001 | -0.0002 | not measured | 44 KiB |
| INT4 weights, INT8 activations | -0.0024 | -0.0074 | 0.42 µs | 22 KiB |

The way the engine is built matters more than the format. A measuring tool in Rust, one step on the same machine:

| Part | Generic x86-64 baseline | AVX2 and FMA allowed |
|---|---|---|
| Front end, log-mel with 40 bands | 4.9 µs | 0.27 µs |
| The model's first layer | 13.3 µs | 0.23 µs |

A training step on the RTX 4090 takes 2.1 to 2.2 ms in FP32, TF32, BF16 and FP16 alike. A real run takes about 24 ms per step. The data loader limits it, which alone needs 24 to 33 ms for a batch, and not the format. Every run uses PyTorch's default: everything is stored in FP32, and cuDNN computes the GRU in TF32.

## Decision

- The final model runs in INT8 in the engine, and the reported results are those of the INT8 model (owner, 2026-12-23).
- Training stays in FP32, which also stays the parity reference. Weights, gradients and updates need finer steps than INT8 has, and no other format trains faster here (owner, 2026-12-23).
- The trained model is quantised after training, weights and activations (W8A8) (owner, 2026-12-23):
  - Weights: symmetric, one scale per row (output) of a matrix.
  - Activations: one scale per frame for the input of each matrix.
  - FP32: the front end, biases, sigmoid and tanh, the recurrent state and the output layer. The state is rounded only as the input of its matrix.
- Every model that is compared with another is also scored in INT8 (owner, 2026-12-23).
- QAT only if post-training quantisation loses noticeably.
- Keep LSTM cell state and gates in higher precision.
- No INT4: it is slower than INT8, because the CPUs have no INT4 arithmetic, and it loses AUC (owner, 2026-12-23).
- Pruning is cut.
- BF16 may be studied in PyTorch only. The Rust engine has no BF16 kernels, and no FP16 or AMX kernels either, unless the owner agrees ([0026](0026-engine-determinism-and-kernel-tiers.md)).

## Consequences

- INT8 belongs to the engine, not to the optional extensions. No INT8 kernel exists yet. `scalar` defines the result, and every tier has to give the same bits. The integer sums are exact; the scales and everything in FP32 follow the FP32 rules of [0026](0026-engine-determinism-and-kernel-tiers.md).
- INT8 is worth its work only in an engine whose plain code is also built with AVX2 and FMA and chosen at run time. Without that, the front end and the first layer alone take 18 µs per step (second table), and INT8 saves less than 1 µs (first table, whose kernels use AVX-512).
- An x86 CPU without VNNI should gain less, because INT8 then takes several instructions per product. This is not measured.

## Open questions

- How is INT8 parity checked: which tolerance, against which reference?
- Which loss of AUC counts as noticeable, so that QAT follows? The three seeds differ by 0.0005 at 0 dB.
- Does the compiler reach the speed of the INT8 kernel written by hand, or does INT8 need a kernel by hand?
- How fast is INT8 on the Xeon Gold 6230? Only Zen 4 is measured.
- How much time would fixed activation scales save? They need no search for the largest value of a frame.
- Are the weights quantised at export, as INT8 tensors in the safetensors file, or by the engine when it loads FP32?
- Does the higher-precision rule apply if the final model is Mamba ([0012](0012-classifier-backbone.md) is Proposed)? The measured GRU keeps its state in FP32.
