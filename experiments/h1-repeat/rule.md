# Hypothesis 1, second test: fixed before its first training (2026-12-23)

Hypothesis 1 of [ADR 0004](../../docs/project/adr/0004-project-scope.md): training with the simulated phone line (8 kHz, G.711 and packet loss) gives a higher F1 on the telephone benchmarks than training without it.

## Why a second test

The first test (branch `exp/h1`: Small, 10,000 steps, no random loudness, five seeds) does not confirm it. F1 at the threshold, with the line minus without:

| Group | Difference | 95 % interval |
| --- | --- | --- |
| Real calls | +0.0285 | -0.0682 to +0.1253 |
| Simulated telephone | +0.0202 | +0.0114 to +0.0290 |

On Simsamu the F1 of the ten checkpoints runs from 0.43 to 0.72. Its calls are about 15 dB quieter than the training clips (median of the 90th percentile of the level: -36.8 against -21.7 dBFS), and no checkpoint had seen random loudness. That this is the reason is an assumption.

This is a follow-up, chosen after the first result was read. The first result stands and is reported next to this one.

## Runs

`medium-50k-loss-s0` to `s4` and `medium-50k-noline-s0` to `s4`, from the commit that adds this file: Medium, 50,000 steps, log-mel, GRU, `--loudness`, seeds 0 to 4. The arms differ in `--packet-loss` against `--no-phone-line` only. Everything else stays at its default.

A run that stops for a technical reason is continued or repeated with the same seed from the same commit. No seed is replaced or added, whatever the result.

## Rule

As in the first test ([benchmark harness spec](../../docs/project/spec/benchmark-harness.md)):

- The exported checkpoint of each run, one threshold per checkpoint: the highest F1 on our validation data at 16 kHz, whole clips. Rows and thresholds are committed before the first prediction. Chunks of 32 ms.
- The row "F1 at the threshold" decides, one pair per seed. The hypothesis holds only if the 95 % interval lies above 0 for both groups: the real calls (`simsamu`, `openvad-medium:callhome`) and the simulated telephone (`openvad-medium-tel:-callhome`, `openvad-medium-tel5:-callhome`, `librivad-medium-tel`, `librivad-medium-tel5`).
- The `tel5` datasets are rendered again with the packet loss of this branch.

Reported beside it, deciding nothing: AUC, F1 at 0.5, every dataset alone, and the spread of the F1 on Simsamu between the seeds against the first test. If that spread does not shrink, loudness was not the reason for it. Tier and number of steps change as well, so a smaller spread does not prove that it was.
