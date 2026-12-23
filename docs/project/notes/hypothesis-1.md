# Hypothesis 1: training with the simulated phone line

Hypothesis 1 of [ADR 0004](../adr/0004-project-scope.md) is **not confirmed**: training with the simulated phone line (8 kHz, G.711 and packet loss) raises the F1 on simulated telephone audio, but not demonstrably on real calls. The hypothesis needs both.

| Group | F1 at the threshold, with minus without the line | AUC, same difference |
| --- | --- | --- |
| Real calls | +0.0285 [-0.0682, +0.1253] | -0.0032 [-0.0450, +0.0386] |
| Simulated telephone | +0.0202 [+0.0114, +0.0290] | +0.0134 [+0.0088, +0.0180] |

Differences are means over five pairs of runs, one pair per seed, with the 95 % interval over the five pairs. A group is the mean over its datasets. "F1 at the threshold" decides; AUC decides nothing.

## Each dataset

F1 at the threshold as the mean over five seeds, with the lowest and the highest seed.

| Group | Dataset | F1 without the line | F1 with the line | Difference in F1 | Difference in AUC |
| --- | --- | --- | --- | --- | --- |
| Real | `simsamu` | 0.569 (0.430 to 0.671) | 0.629 (0.519 to 0.716) | +0.0597 [-0.1343, +0.2537] | -0.0030 [-0.0867, +0.0806] |
| Real | `openvad-medium`, CallHome rows | 0.976 (0.974 to 0.978) | 0.974 (0.973 to 0.975) | -0.0026 [-0.0057, +0.0002] | -0.0034 [-0.0128, +0.0059] |
| Simulated | `openvad-medium-tel` without CallHome | 0.836 (0.827 to 0.841) | 0.850 (0.846 to 0.851) | +0.0138 [+0.0061, +0.0214] | +0.0096 [+0.0044, +0.0147] |
| Simulated | `openvad-medium-tel5` without CallHome | 0.826 (0.819 to 0.832) | 0.847 (0.843 to 0.848) | +0.0204 [+0.0124, +0.0284] | +0.0135 [+0.0082, +0.0188] |
| Simulated | `librivad-medium-tel` | 0.888 (0.877 to 0.900) | 0.908 (0.906 to 0.913) | +0.0202 [+0.0091, +0.0313] | +0.0136 [+0.0085, +0.0187] |
| Simulated | `librivad-medium-tel5` | 0.878 (0.863 to 0.891) | 0.905 (0.901 to 0.911) | +0.0266 [+0.0131, +0.0401] | +0.0170 [+0.0118, +0.0221] |

- **Simulated telephone:** every dataset improves with every seed.
- **CallHome:** no difference that the five pairs can show.
- **Simsamu:** the seed decides more than the training does. No number of the real group can be read without this spread.

## Why Simsamu varies so much

Not known. One difference stands out: the 61 calls are about 15 dB quieter than the training clips of the Medium tier. The level of a file is the 90th percentile of the RMS of its 32 ms frames.

| Audio | 10 % of the files below | Median |
| --- | --- | --- |
| Simsamu, 61 calls | -43.5 dBFS | -36.8 dBFS |
| Training clips (1,500 of the Medium tier) | -28.5 dBFS | -21.7 dBFS |

In the Medium tier, 1.7 % of the clips are quieter than the median call. The ten runs trained on the Small tier, whose levels were not measured, and without random loudness.

## How it was measured

- Runs: `small-logmel-gru-loss-s0` to `s4` (`--packet-loss`) and `small-logmel-gru-noline-s0` to `s4` (`--no-phone-line`), commit `bbd0e208`: Small tier, 10,000 steps, log-mel, GRU. The seeds of a pair are equal.
- Scores: branch `exp/h1`, commit `7585b927`, chunks of 32 ms, on phobos and the workstation, evaluated on 2026-12-23. One threshold per checkpoint, the one with the highest F1 on the validation data at 16 kHz; rows and thresholds were committed before the first prediction.
- The `tel5` datasets and the training use the packet loss of [ADR 0021](../adr/0021-telephone-channel-simulation.md) as of these commits.
- Fearless Steps belongs to the real calls as well; it is not scored.

## Second test

A follow-up with the same rule, chosen after this result was read: Medium tier, 50,000 steps and random loudness, five seeds per arm. Its rule is committed before its first training (branch `exp/h1-repeat`, `experiments/h1-repeat/rule.md`). It has no result yet, and it does not replace the first one.
