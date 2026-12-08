# 0020: Evaluation benchmarks

Status: Proposed

## Context

RQ3 compares OpenVAD with the reference VADs ([0003](0003-isolated-benchmark-adapters.md)) on our own test set and an independent real-world benchmark ([0004](0004-project-scope.md)).
The [benchmark prediction spec](../spec/benchmark-predictions.md) and the [benchmark harness spec](../spec/benchmark-harness.md) feed every system the same fixed chunks; each adapter buffers to its model's native call size, and outputs map onto the 10 ms grid by causal hold.
pyannote, LibriVAD ViT and NeMo MarbleNet are the exceptions: non-causal because they run on the whole file, labelled as such, upper bounds only (owner, 2026-12-04 and 2026-12-08).
MarbleNet is among them because it has no streaming mode (owner, 2026-12-08).
Look-ahead is allowed and counts as algorithmic latency (owner, 2026-12-04).

## Proposal

### Benchmarks

Five benchmarks, each measuring something the others do not:

| Benchmark | Measures for RQ3 | Audio | Labels | Metrics |
| --- | --- | --- | --- | --- |
| AVA-Speech (151 of the 160 labelled videos, each cut to its labelled 15-minute span) | real-world generalisation: film audio with music and noise, never trained on | 44.1 or 48 kHz stereo, downmixed and resampled offline to 16 kHz with ffmpeg, version recorded in the manifest (owner, 2026-11-04) | human, segments in 4 classes; frame speech if any speech class covers most of it | frame AUC and AP, F1 at the dev threshold, miss and false-alarm rates, per class |
| Fearless Steps SAD (Phase 4 corpus) | real narrowband telephone-like channels with human labels | 8 kHz; upsampled 2:1 with the OpenVAD interpolator, so it exists only in the 8 kHz condition | human speech segments | official DCF = 0.75 P_miss + 0.25 P_FA with the official collar, plus the frame metrics above |
| LibriVAD `medium` test, and `small` test as an independent benchmark row (owner, 2026-12-01); neither is trained on (owner, 2026-11-04), and `small` train is unused (owner, 2026-12-01) | controlled noise type and SNR, seen and unseen noise | 16 kHz | forced alignment, per sample, mapped to 10 ms by majority | frame AUC, EER and minDCF as in the LibriVAD paper, per noise, SNR and form (concatenated or not) |
| Picovoice voice-activity-benchmark | comparison with published ROC curves at 0 dB | 16 kHz, rebuilt with the pinned upstream mixer | energy-based on the clean speech, 32 ms frames, unknown frames ignored | ROC (true and false positive rate per threshold) on the upstream 32 ms frames, AUC |
| Simsamu (61 simulated French emergency calls, [0018](0018-datasets.md)) | real telephone channel in the target domain: French conversations with natural turn-taking | 8 kHz AAC, decoded and upsampled 2:1 with the OpenVAD interpolator, so it exists only in the 8 kHz condition | RTTM speaker turns, pauses inside a turn count as speech | frame metrics above with a ±0.25 s collar around every turn boundary (not scored), and without a collar (owner, 2026-11-01); per role, since only the caller side is a telephone channel |

Published Picovoice curves are cited only; Cobra is commercial and is not run.

### Own test set

- Test-broad: the test split of every [0018](0018-datasets.md#splits) source, with conditions drawn like train (owner, 2026-11-03), reported as one pooled number over all its rows, competing talkers left in, not per dataset (owner, 2026-12-04). Its size follows from the 0018 splits. It gives the headline numbers. The DEMAND noise that its augmented sources draw comes from the six test scenes (DLIVING, NRIVER, OMEETING, PSTATION, SCAFE, TMETRO; [spec](../spec/dataset-construction.md#acoustic-mix-augmented-sources)), and its LibriVAD part is `medium` test as generated (owner, 2026-11-06), which brings its own noise (see [Noise in the test audio](#noise-in-the-test-audio)). The drawn DEMAND noise is seen noise for Big, because LibriVAD `medium` train, which Big trains on whole, holds channels 1 to 12 of every DEMAND scene; Small and Medium train on a part of it whose scene coverage is not measured, so for them the noise is not claimed unseen ([spec](../spec/dataset-construction.md#acoustic-mix-augmented-sources)); the thesis states this beside the Test-broad results (owner, 2026-11-18, 2026-12-01). MUSAN's 9.7 minutes are shared by all splits and are seen noise, with the share of the draws given in the [spec](../spec/dataset-construction.md#acoustic-mix-augmented-sources). Its City noise is WHAM! `tt` (proposed, as in LibriVAD).
- Test-grid: a paired factorial grid on LibriSpeech `test-clean` and SWC German test, with 19 acoustic × 7 channel cells plus 32 packet-loss cells (165 cells), about 60 utterances per language in every cell, about 130 h. It shows where each system breaks.
- Test-unseen-noise: the same draws as Test-broad with WHAM! `tt` in place of the ambient pool. `tt` is this pool's noise (owner, 2026-11-03). Since `tt` is also City noise in Test-broad, its definition is revisited when it is built (deferred).
- Metrics: frame AUC and AP, F1 at the dev threshold, miss and false-alarm rates, BG-FAR and the P_miss on the dominant speaker while a competing talker also speaks ([0022](0022-frame-labels.md#background-false-alarm-rate)) and DCF (0.75 P_miss + 0.25 P_FA, as for Fearless Steps).
  BG-FAR and this P_miss are available only on samples where we mixed a competing talker (owner, 2026-12-04).
- LibriSpeech `test-clean` is benchmark audio and is never read directly; it reaches the test split through LibriVAD only ([0018](0018-datasets.md#splits)). Its labels are the Zenodo alignments (owner, 2026-11-04).

### Conditions

Three conditions over validation and test (owner, 2026-11-06):

- 16 kHz: the stored audio.
- 8 kHz: derived from the same test set with the OpenVAD resampler (decimate, interpolate; no G.711), so bandwidth is the only variable.
- Telephone: decimate, G.711, interpolate, a labelled third condition for the target domain.
  Nothing is stored at 8 kHz, so the condition is rendered to files before prediction, since prediction and scoring are separate steps ([0021](0021-telephone-channel-simulation.md)).

Samples whose `band` is `narrow_leg` or `narrow_native` stay in every condition and are reported through `band`.

### Scoring

- Every system, reference VADs included, is scored on its raw `speech_prob` against the threshold from dev. Post-processing is not part of the benchmark (owner, 2026-11-04). Where post-processing runs is open in [0005](0005-pipeline-stages.md).
- Thresholds (owner, 2026-11-01): one threshold for all benchmarks, chosen on our own dev split ([0018](0018-datasets.md#splits), never trained on); headline F1, miss and false-alarm rates use it. Fearless Steps additionally reports a labelled second operating point tuned on its official Dev split and applied to Eval. AUC, ROC and the official DCF need no threshold.
- [The first baseline](0004-project-scope.md) scores every system at its default threshold, never tuned (owner, 2026-12-04); the dev threshold above stays the rule for the thesis results.
- OpenVAD labels only the dominant speaker as speech, while the reference VADs and AVA-Speech count any speech ([0022](0022-frame-labels.md)). The task difference is stated wherever results are compared.
- Bootstrap confidence intervals over bootstrap units (speakers, calls, clips or clean utterances, not files) and the speech prior are reported for every benchmark ([0004](0004-project-scope.md), [harness spec](../spec/benchmark-harness.md#datasets)) (owner, 2026-12-04).

### Reporting

- Results are per dataset only: no per-language results and no per-family headline (owner, 2026-11-04).
  Test-broad is the exception: one pooled number (owner, 2026-12-04).
- There is no macro average over English, German and French (owner, 2026-11-03).
- There is no unseen-language test; the thesis claims nothing about unseen languages (owner, 2026-11-04).

### Noise in the test audio

- The Picovoice benchmark mixes whole files from all 16 channels of 10 DEMAND environments (DKITCHEN, DWASHING, NFIELD, NPARK, NRIVER, OHALLWAY, OOFFICE, PSTATION, STRAFFIC, TCAR) into LibriSpeech `test-clean`. Its speech is held out. Four of the ten (DWASHING, NFIELD, OHALLWAY, TCAR) are train scenes of the [spec](../spec/dataset-construction.md#acoustic-mix-augmented-sources) and the other six are validation or test scenes, so Picovoice results are reported as partly seen noise (owner, 2026-11-18). For Big all ten are seen, through LibriVAD `medium` train; for Small and Medium the other six are not claimed unseen (owner, 2026-12-01).
- LibriVAD's City noise is cut from WHAM! by split: train from `tr`, validation from `cv`, test from `tt` ([0018](0018-datasets.md)). WHAM! `tt` never enters training, so the City test noise is unseen; `tr` is training noise ([spec](../spec/dataset-construction.md#acoustic-mix-augmented-sources)).
- LibriVAD `medium` test noise uses channels 15 and 16 of every DEMAND scene and its validation noise channels 13 and 14, while every tier trains on all 16 channels of the six train scenes ([spec](../spec/dataset-construction.md#acoustic-mix-augmented-sources)). So for every tier the LibriVAD part of Test-broad (and of validation) carries noise of those six train scenes and is seen noise there (owner, 2026-11-20, 2026-12-01). This is stated wherever LibriVAD results are reported.
- The LibriVAD paper calls Babble, SSN and Domestic noise unseen for its models. OpenVAD trains on all nine categories, so for OpenVAD they are seen noise, and this is stated wherever LibriVAD results are reported.

## Consequences

- Fearless Steps and Simsamu add a third kind of condition: native narrowband audio, not derived from the 16 kHz test set.
- Simsamu is small (61 recordings, 14 speakers) and simulated, so its bootstrap confidence intervals are wide; its turn labels favour systems that bridge short pauses.
- AVA-Speech results use 151 videos and cannot be compared one to one with papers that used all 160.
- LibriVAD paper numbers use the `small` test set, which is generated as well; `medium` test-clean is a superset of its speech files but mixes different noise segments.

## Open questions

- What the 19 acoustic, 7 channel and 32 packet-loss cells of Test-grid are, and how the channel cells map to the groups of [0021](0021-telephone-channel-simulation.md). Neither the tree nor git history defines them.
- Which Fearless Steps splits have public reference labels, and the official collar for Phase 4.
- How 10 ms outputs are scored on Picovoice's 32 ms frames.
- Whether "one threshold" means one per system, and whether the 8 kHz condition gets its own dev threshold or reuses the 16 kHz one.
- Whether the DEMAND environment list above matches upstream Picovoice; the fetcher does not confirm it.

## Deferred

- The AVA-Speech 16 kHz step: the fetcher only cuts with ffmpeg and keeps the source rate, so the resampling step does not exist yet and must record its own ffmpeg version.
- Running the 8 kHz and telephone conditions (need the OpenVAD resampler and the G.711 transform).
- Scoring of the other benchmarks (AVA-Speech, Fearless Steps, Picovoice, Simsamu, LibriVAD `small` test for accuracy), thresholds tuned on our dev split and the OpenVAD adapters; the [benchmark harness spec](../spec/benchmark-harness.md#deferred) lists them.
- Onset-latency evaluation under noisy labels (S4VAD 2026).

## References

- AVA-Speech 2018, kiloVAD 2026, S4VAD 2026, LibriVAD 2025
- Picovoice voice-activity-benchmark, commit `38351b25ba883d4ae414bd48e16e8d4999813edf`
- Fearless Steps Challenge Phase 4, scoring toolkit `aditya-joglekar/fs02_scoring_toolkit`
