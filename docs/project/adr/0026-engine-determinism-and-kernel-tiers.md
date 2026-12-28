# 0026: Engine determinism and kernel tiers

Status: Accepted (2026-11-04)

## Context

The engine is hand-written ([0001](0001-no-onnx-in-engine.md)) and the wheel for each architecture must run correctly on every machine of that architecture in [build-and-hardware.md](../notes/build-and-hardware.md): Zen 4, Zen 5 (possible upgrade), Apple M3 Pro, Sapphire Rapids and Cascade Lake.
Wide SIMD pays off at VAD size (hidden size 64 to 128) only with a batch API across concurrent streams, because per-call overhead dominates.
Cascade Lake lowers its clock under heavy 512-bit instructions, and the slowdown also affects other services on that core.

## Decision

### Determinism

Engine output is bitwise identical across all kernel tiers and all machines.

- Canonical reduction order: every dot product and reduction uses a fixed number of partial accumulators and a fixed final pairwise summation tree; tail handling is part of the definition. Scalar, NEON, AVX2 and AVX-512 implement exactly the same order.
- `f32::mul_add` (FMA) is used explicitly in every tier, scalar included. No fast-math, no reassociation.
- Transcendentals never use the platform libm. All tiers use the same choice: the pure-Rust `libm` crate per lane, or one shared polynomial with the same `mul_add` sequence.
- No FTZ/DAZ changes; MXCSR and FPCR stay at their defaults. If denormals become a performance problem, measure first and ask the owner.
- One stream runs on one thread. No reduction depends on the thread count.
- The 2:1 decimator and interpolator follow the same rules ([0009](0009-native-16khz-and-one-resampler.md)).
- INT8 outputs are also bitwise identical across tiers, because integer accumulation is exact. The notes require the +128 activation offset with a precomputed correction term, the non-saturating instruction, and a proof that the i32 accumulators cannot overflow.

Required tests:

1. Every tier available on the machine against `scalar`, bitwise.
2. Committed golden checksums for a fixed test file, verified on every machine and on the CI runner (owner, 2026-12-27).
3. PyTorch parity per layer within the limits of [0002](0002-safetensors-weights.md), offline and streaming. The resampler has no PyTorch mirror, so tests 1 and 2 cover it.

### Kernel tiers

In implementation order:

1. `scalar`: always present; the reference that defines the canonical result.
2. `neon` (aarch64).
3. `avx2` (`avx2` + `fma`).
4. `avx512` (`avx512f` + `avx512bw` + `avx512vl`).
5. `avx512vnni`: the INT8 dot product in one instruction. Every tier has to compute INT8, the final precision ([0016](0016-int8-ptq-optional-pruning-cut.md)) (owner, 2026-12-23).

What is written by hand, and what the compiler does (owner, 2026-12-22):

- The engine gets a second build of its plain code with AVX2 and FMA allowed, chosen at run time: the same source compiled twice into one binary, once inside `#[target_feature(enable = "avx2,fma")]` functions, and picked by feature detection. No compiler flag changes. On the generic x86-64 baseline every `mul_add` is a function call, which keeps the compiler from vectorising.
- The compiler comes first: the plain code is written in a form that it can vectorise, and no kernel is written by hand unless the finished model turns out too slow. Over the compiler's code with AVX2 and FMA a kernel by hand gains about 1.3x for the FFT, 1.0x to 1.5x for matrix products with 40 inputs or more, and about 2x for shorter rows (notebook 09, Zen 4, load average 1.0 on 12 cores at the start of the run).
- A speed test is to notice when a compiler update loses the speed of the second build, since the bitwise tests cannot: slow code gives the same bits. What it compares and where it runs is open (see Open questions).
- The rule on bits stays: the second build is bitwise identical to `scalar`, like every tier, and test 1 covers it.

None of this is built yet, except that the resampler has such a path for its own code (see Consequences). The measurements behind it are in [notebook 09](../../../training/notebooks/09_speed.ipynb).

Rules for all tiers:

- Tiers are selected at runtime by feature detection, never by `target-cpu` at compile time. Release artefacts (wheels) target the generic baselines.
- `target-cpu` is never committed. Local `target-cpu` experiments are fine, but must be stated with any reported number.
- `OPENVAD_KERNEL` forces a tier (for example `scalar`, `neon`, `avx2`, `avx512`, `avx512vnni` or `auto`). An unsupported tier is an error, not a fallback. The selected tier is exposed via the API and logged, so every benchmark reports it.
- "Widest wins" is never hard-coded. `avx2` against `avx512` on the company cluster is measured under realistic full-node load, and the tier preference stays configurable.
- No BF16, FP16 or AMX kernels without asking the owner.
- The single-stream API stays extensible to a batched multi-stream step.

## Consequences

- No second tier, INT8 kernel, multi-accumulator pairwise summation tree, `OPENVAD_KERNEL` or streaming API exists yet; each is added with its first user. The current `linear` and 2:1 resampler ([0009](0009-native-16khz-and-one-resampler.md)) use a single `mul_add` accumulator chain per output until the canonical order above is implemented. `linear` is scalar only. On x86-64 with AVX2 and FMA, detected at run time, the resampler computes several outputs side by side, one chain each, which changes no bit (owner, 2026-12-22); this is not the `avx2` tier.
- The first golden checksum is the bitwise known vector in `inferencing/openvad-core/tests/resample.rs`: 80 fixed input samples, and the exact `f32` bit patterns of the 40 decimated outputs and of the 80 interpolated outputs of its first 40 samples, compared on every machine. It covers the resampler only, with a fixed input vector rather than a test file. Test 1 (every tier against `scalar`) waits for a second tier; the same test file compares the resampler's side-by-side path with its one-output-at-a-time path, bitwise.

## Open questions

- Pure-Rust `libm` per lane, or one shared polynomial for the transcendentals? The notes allow either; accuracy of a polynomial is checked against `libm`.
- Which CPU model(s) does the company cluster have, and are the nodes homogeneous? This decides which tiers matter.
- From which time per step on is the finished model too slow, so that the FFT and the matrix products get kernels by hand?
- Is the second build part of the `avx2` tier or a tier of its own, with its own name for `OPENVAD_KERNEL`?
- What does the speed test compare, and where does it run? Times on a loaded machine vary too much for a fixed limit.

## References

- [build-and-hardware.md](../notes/build-and-hardware.md): ISA matrix, kernel tiers and determinism rules.
