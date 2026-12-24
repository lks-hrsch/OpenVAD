# 0017: Experiment budget

Status: Proposed

## Context

The full grid (windows × representations × backbones × seeds) is several hundred runs, but week 10 is the only slot for variants.
A native 8 kHz model is an optional extension ([0009](0009-native-16khz-and-one-resampler.md)), not a grid axis.
Ablations are proposed in [0006](0006-window-and-stride.md), [0010](0010-signal-representation.md) and [0012](0012-classifier-backbone.md).

## Proposal

- Vary one factor at a time around a baseline (log-mel ([0010](0010-signal-representation.md)) → conv → LSTM/GRU, 16 kHz, FP32), ≈ 20 configs. Window and stride follow [0006](0006-window-and-stride.md), which is Open; 32/16 ms is the proposed window and stride, open in 0006.
- Stages (owner, 2026-11-04):
  - OpenVAD Small compares architectures (owner, 2026-12-01) and finds hyperparameters;
  - the full training runs on one of the tiers, and scaling tests across the tiers decide which (owner, 2026-12-01).
- Screen with 1 seed; use 3 seeds only for winners and headline results, on the tier of the full training.
- The tiers Small, Medium, Large and Big are nested, each a superset of the one below (owner, 2026-11-27), and each has a train, validation (dev) and test split (owner, 2026-11-06; [0018](0018-datasets.md#tiers)).
- LibriVAD test splits are never trained on: `medium` test and `small` test are benchmarks (owner, 2026-11-04; [0020](0020-evaluation-benchmarks.md)). Nothing trains on `small` train (owner, 2026-12-01).
- LibriVAD `medium` train reaches training through the tiers: Small and Medium take rows of it, as English's only source ([0028](0028-small-tier.md), [0029](0029-medium-tier.md)) (owner, 2026-11-27).
- Early stopping and checkpoint choice use a fixed subset of 15 to 30 h of dev.
- The training loop validates on whole clips (owner, 2026-12-22): Small's 3,842 validation clips, whatever tier a run trains on. They are 11.3 h, less than those 15 to 30 h.
  The exported weights are those with the best AUC over all frames of these clips, so a clip counts by its length: 63% of the frames lie behind the first 4 s, the length of a training segment.
  The first 4 s of each clip give other distances between the models. For eight checkpoints on Small, themselves chosen on the first 4 s, whole clips raise the AUC of the seven recurrent runs by 0.003 to 0.005 and lower that of the one run with convolutions by 0.003, so the gap between that run and three GRU seeds is 0.015 on whole clips and 0.007 on the first 4 s. PCEN leads log-mel by 0.0001 on whole clips and by 0.0005 on the first 4 s (means of three seeds each; on Medium it does not, [0010](0010-signal-representation.md)), and on whole clips single seeds differ by up to 0.0025.
- Retune the 2 or 3 best configurations on the tier of the full training (learning rate, width, epochs) before their seeds.
- Compare runs by steps or frames seen, not by epochs.
- Every model that is compared with another is scored in FP32 and in INT8 ([0016](0016-int8-ptq-optional-pruning-cut.md)) (owner, 2026-12-23). Other number formats only on the final model.

## Open questions

- Which tier the full training uses; scaling tests across the tiers decide it (owner, 2026-12-01). Large is not defined ([0018](0018-datasets.md#tiers)).
- What does the budget cap: the number of configurations per axis, the number of runs, or GPU-hours? Only about 20 configurations are fixed so far.
- Is week 10 the variants slot, and where is the work plan?
- Where does the optional native 8 kHz model ([0009](0009-native-16khz-and-one-resampler.md)) fit in the budget?
