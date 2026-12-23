# 0010: Signal representation

Status: Proposed

## Context

All common frontends share four steps: auditory-scale filterbank → envelope + framing (commonly ~10 ms; ours is open in [0006](0006-window-and-stride.md)) → compression → optional discrete cosine transform.
The framing (window and stride) is open in [0006](0006-window-and-stride.md).

- Zhao & Wang 2013: GFCC's noise robustness comes from the cube-root compression, not the gammatone filters. MFCC with cube root beats GFCC (28.5 vs. 16.4 % SID at 0 dB).
- LEAF: mel + PCEN already reaches 76.4 vs. 76.9 % for full LEAF.
- Anderson et al. 2023, on VAD: learnable filters barely move; static log-mel has the best AUC (0.881).
- Meng et al. 2024: only PCEN learns.
- EfficientLEAF: no clear advantage over mel, LEAF ~340× slower.
- Su et al. 2026: MFCC vs. FBANK is a small, metric-dependent difference for small VADs.
- Mohamed et al. 2012 / Purwins et al. 2019: no discrete cosine transform before neural nets.

Measured on 2026-12-23: log-mel against PCEN with trained parameters, both on 40 mel energies, in the GRU model. Three seeds each of 50,000 steps on Medium, with a random gain of -30 to +10 dB on every training clip. AUC per frame on whole clips, Small's validation split ([0017](0017-experiment-budget.md)). The columns are means over the seeds; the difference is PCEN minus log-mel with its 95 % interval (pooled t interval, 4 degrees of freedom).

| Gain on the validation clips | Checkpoint | Log-mel | PCEN | Difference |
|---|---|---|---|---|
| none | exported (best validation AUC) | 0.97762 | 0.97650 | -0.00112 (-0.00229 to +0.00005) |
| none | last step | 0.97684 | 0.97526 | -0.00158 (-0.00279 to -0.00036) |
| -40 dB, outside the trained range | exported | 0.97499 | 0.97197 | -0.00302 (-0.00655 to +0.00051) |

The rule was fixed before the first run. PCEN is taken if its interval lies above 0 without a gain, for both checkpoints, or, after a tie there, at -40 dB for the exported one. It did neither. The rule reads validation data only, no benchmark. Its limits: with three seeds, differences below about 0.0012 without a gain and 0.0035 at -40 dB stay invisible, and Medium's additional sources are judged on Small's clips.

## Proposal

- The model's input is log-mel (owner, 2026-12-23): the natural logarithm of 40 mel band energies, as measured above and defined in the [model weights spec](../spec/model-weights.md).
- Ablations: (1) compression log vs. cube root, with PCEN measured above; (2) mel vs. equivalent rectangular bandwidth (gammatone) weighting in the FFT domain (same cost); (3) MFCC vs. FBANK (discrete cosine transform on/off).
- The STFT magnitude, the logarithm of its square and PCEN stay in the PyTorch model as variants for comparison.
- LEAF and SincNet are only cited, not implemented in Rust. Both use symmetric (non-causal) filters.

## Consequences

- One frontend at 16 kHz serves both input rates, because the engine upsamples 8 kHz input ([0009](0009-native-16khz-and-one-resampler.md)).
- Engine output is bitwise identical across kernel tiers and uses no platform libm for transcendentals ([0026](0026-engine-determinism-and-kernel-tiers.md)). The logarithm therefore needs a shared deterministic implementation in the Rust engine.
- Log-mel keeps no state between frames: the front end holds only the samples of its window.
- The parity limit of [0002](0002-safetensors-weights.md) cannot hold for log-mel. Which limit replaces it is an open question there, to be answered before the port to Rust.

## Open questions

- Which further frontends, beyond log-mel and the three ablations, are explored in PyTorch?

## References

- Davis & Mermelstein 1980
- Mohamed et al. 2012
- Shao, Srinivasan & Wang 2007 and Shao & Wang 2008 (GFCC)
- Zhao & Wang 2013
- Valero & Alías 2012
- Wang et al. 2017 (PCEN)
- Zeghidour et al. 2021 (LEAF)
- Schlüter & Gutenbrunner 2022 (EfficientLEAF)
- Anderson, Kinnunen & Harte 2023
- Meng et al. 2024
- Ravanelli & Bengio 2018 (SincNet)
- Su et al. 2026
- Purwins et al. 2019
