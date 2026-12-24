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
| Picovoice voice-activity-benchmark | comparison with published ROC curves at 0 dB | 16 kHz, rebuilt with the pinned upstream mixer | energy-based on the clean speech, 32 ms frames; each 10 ms output frame takes the label of the label frame nearest its start, as upstream does for engine frames of any length, and unknown frames are masked (owner, 2026-12-11) | ROC (true and false positive rate per threshold) on the 10 ms output frames, AUC; no confidence interval, since the benchmark is one recording (owner, 2026-12-11) |
| Simsamu (61 simulated French emergency calls, [0018](0018-datasets.md)) | real telephone channel in the target domain: French conversations with natural turn-taking | 8 kHz AAC, decoded and upsampled 2:1 with the OpenVAD interpolator, so it exists only in the 8 kHz condition | RTTM speaker turns, pauses inside a turn count as speech | frame metrics above with a ±0.25 s collar around every turn boundary (not scored), and without a collar (owner, 2026-11-01); the pass with a collar reports the frame metrics only, and the boundary delays of both passes come from the labels without the collar (owner, 2026-12-11); per role, since only the caller side is a telephone channel |

Published Picovoice curves are cited only; Cobra is commercial and is not run.

### Own test set

- Test-broad: the test split of every [0018](0018-datasets.md#splits) source, with conditions drawn like train, reported as one pooled number over all its rows, competing talkers left in, not per dataset (owner, 2026-12-04). Its size follows from the 0018 splits. It gives the headline numbers. The DEMAND noise that its augmented sources draw comes from the six test scenes (DLIVING, NRIVER, OMEETING, PSTATION, SCAFE, TMETRO; [spec](../spec/dataset-construction.md#acoustic-mix-augmented-sources)), and its LibriVAD part is `medium` test as generated (owner, 2026-11-06), which brings its own noise (see [Noise in the test audio](#noise-in-the-test-audio)). The drawn DEMAND noise is seen noise for Big, because LibriVAD `medium` train, which Big trains on whole, holds channels 1 to 12 of every DEMAND scene; Small and Medium train on a part of it whose scene coverage is not measured, so for them the noise is not claimed unseen ([spec](../spec/dataset-construction.md#acoustic-mix-augmented-sources)); the thesis states this beside the Test-broad results (owner, 2026-11-18, 2026-12-01). MUSAN's 9.7 minutes are shared by all splits and are seen noise, with the share of the draws given in the [spec](../spec/dataset-construction.md#acoustic-mix-augmented-sources). Its City noise is WHAM! `tt` (proposed, as in LibriVAD).
- Test-grid: a paired factorial grid on LibriSpeech `test-clean` and SWC German test, with 19 acoustic × 7 channel cells plus 32 packet-loss cells (165 cells), about 60 utterances per language in every cell, about 130 h. It shows where each system breaks.
  - Its 32 packet-loss cells are loss rates of 1, 5, 10 and 20%, mean bursts of 1.4, 2.5, 4.5 and 10 packets of 20 ms, and two concealments, pitch repetition and zeros, all on the telephone condition. The cells at 1% with bursts of 10 packets get 120 utterances per language, all others 60 (owner, 2026-12-22).
  - 5% is the rate of the telephone condition with packet loss, and 10 packets are 200 ms, the G of [0022](0022-frame-labels.md#gap-rule). With 60 utterances of 24 s, the length that 130 h come to, a pattern has about 160 bursts or more; 1% with 10 packets has only 71, 18 of the utterances lose nothing, and the realised rate varies by 17%, hence the 120.
  - Proposed: both concealments and all systems get the same lost packets and every cell the same utterances, so differences are paired; the realised loss rate is reported with each cell; a burst ends after 1 s at the latest (at a mean of 10 packets, one in 190 would be longer).
- Test-unseen-noise: the same draws as Test-broad with WHAM! `tt` in place of the ambient pool. `tt` is this pool's noise (owner, 2026-11-03). Since `tt` is also City noise in Test-broad, its definition is revisited when it is built (deferred).
- Metrics: frame AUC, AP, EER and LibriVAD minDCF, F1 at the dev threshold, miss and false-alarm rates, DetER, BG-FAR and the P_miss on the dominant speaker while a competing talker also speaks ([0022](0022-frame-labels.md#background-false-alarm-rate)); Fearless Steps DCF (`0.75 P_miss + 0.25 P_FA`) applies to Fearless Steps only (deferred with it).
  BG-FAR and this P_miss are available only on samples where we mixed a competing talker (owner, 2026-12-04).
- LibriSpeech `test-clean` is benchmark audio and is never read directly; it reaches the test split through LibriVAD only ([0018](0018-datasets.md#splits)). Its labels are the Zenodo alignments (owner, 2026-11-04).

### Conditions

Three conditions over validation and test (owner, 2026-11-06), and a proposed fourth:

- 16 kHz: the stored audio.
- 8 kHz: derived from the same test set with the OpenVAD resampler (decimate, interpolate; no G.711), so bandwidth is the only variable.
- Telephone: decimate, G.711, interpolate, a labelled third condition for the target domain.
  The test set is stored at 16 kHz, so the condition is rendered to files before prediction, since prediction and scoring are separate steps ([0021](0021-telephone-channel-simulation.md)).
- Telephone with 5 % packet loss, a fourth condition (proposed): the telephone condition with 20 ms packets lost in bursts and concealed on the 8 kHz signal after G.711, by the loss and concealment steps of training ([0021](0021-telephone-channel-simulation.md)); the mean burst length is drawn per file. Every frame keeps its label, also where the concealment is silent. It shows what packet loss costs each system, and whether training with loss helps. It is rendered and scored like the telephone condition, own dev threshold included.

The harness renders the 8 kHz and telephone conditions for the LibriVAD `medium` and `openvad-medium` test sets, each as its own dataset (owner, 2026-12-11); the rules are in the [harness spec](../spec/benchmark-harness.md). The telephone condition uses A-law for every file until the gateway query of [0021](0021-telephone-channel-simulation.md) has run (owner, 2026-12-11).
One row does not share this audio: `alkove-8k` reads both conditions at 8 kHz and upsamples them with its own resampler ([harness spec](../spec/benchmark-harness.md#systems)) (owner, 2026-12-22).

Samples whose `band` is `narrow_leg` or `narrow_native` stay in every condition (in pooled numbers for now; per-`band` breakdowns are deferred in the [harness spec](../spec/benchmark-harness.md#deferred)).

### Scoring

- Every system, reference VADs included, is scored on its raw `speech_prob` against the threshold from dev. Post-processing is not part of the benchmark (owner, 2026-11-04). Where post-processing runs is open in [0005](0005-pipeline-stages.md).
- Thresholds (owner, 2026-11-01): one threshold for all benchmarks, chosen on our own dev split ([0018](0018-datasets.md#splits), never trained on); headline F1, miss and false-alarm rates use it. It is one threshold per system and version, chosen by maximising F1 on dev (owner, 2026-12-11); Silero VAD's is tuned for its pinned version 6.3 ([0003](0003-isolated-benchmark-adapters.md)) (owner, 2026-12-10). For the 8 kHz and telephone conditions the tables report both the transferred 16 kHz threshold and the condition's own dev threshold, chosen on the dev split rendered the same way as the test set (owner, 2026-12-11). Fearless Steps additionally reports a labelled second operating point tuned on its official Dev split and applied to Eval. AUC, ROC and the official DCF need no threshold.
- [The first baseline](0004-project-scope.md) scores every system at its default threshold, never tuned (owner, 2026-12-04). Its numbers are labelled untuned, each carries the source of its threshold (default or dev), and the threshold-free metrics are reported beside them (owner, 2026-12-11). The dev threshold above stays the rule for the thesis results.
- OpenVAD labels only the dominant speaker as speech, while the reference VADs and AVA-Speech count any speech ([0022](0022-frame-labels.md)). The task difference is stated wherever results are compared.
- Bootstrap confidence intervals over bootstrap units (speakers, calls, clips or clean utterances, not files) and the speech prior are reported for every benchmark ([0004](0004-project-scope.md), [harness spec](../spec/benchmark-harness.md#datasets)) (owner, 2026-12-04).

### Boundary metrics

- Onset delay and offset (end-of-speech) delay are reported side by side; the rules and the columns are in the [harness spec](../spec/benchmark-harness.md#scoring). Offset delay alone rewards a system that signals speech-off early. The counts of scored onsets and offsets are printed beside each median (owner, 2026-12-11), because an offset is scored only where the segment was detected, so each system's scored set differs.
- False speech-off rate, reported beside offset delay (owner, 2026-12-11): the drops of the output (5 consecutive frames below the threshold) inside a reference speech segment that are recovered before the segment ends, per second of reference speech in the detected segments. A drop that starts before the segment's onset is detected does not count, and a drop is cut at the segment end (a masked frame ends a segment, harness spec). The delays and the premature-offset count of the harness spec do not count these drops. Motivation: RealtimeVAD wraps Silero with a rule that compares the audio level with the room's noise every 10 ms and emits an early `pause` event. Its README (CHANGELOG head 0.1.1, read 2026-12-11) reports, on 3,153 turns of one speaker, a `pause` a median 92 ms before Silero's probability falls below 0.5, and 1.8 `pause` events followed by more speech per second of speech against 0.16 for Silero (self-reported; the README's headline median has changed twice, and an earlier revision said 110 ms). Pauses shorter than G = 200 ms ([0022](0022-frame-labels.md#gap-rule)) are labelled speech, so the rate depends on G.
- DetER, a derived column on every frame-metric table (owner, 2026-12-11): (misses + false alarms) divided by the reference speech, as in pyannote.metrics and as ClusterVAD reports it. It follows from the reported P_miss, P_FA and speech prior as P_miss + P_FA (1 - prior) / prior, so it needs no new counts. Papers that report it add their own collar or merging, so a number is comparable only under the same rules.
- Event-level hygiene after Skantze 2026, who shows that the event-based scoring of TurnBench v1 can be saturated by causal rules on Silero's voice activity without predicting turn-taking. His recommendations: filter both classes the same way, read a system's output before the outcome is known, and, where event-based scoring is kept alongside, report high latency percentiles and the number of predictions per event, with every false positive counted. His rules run on Silero VAD v5. The harness spec meets most of this: one detected run per reference segment settles an onset, its reference-side filters are the same for every system, probabilities are held causally and both delays are reported. Two gaps, both closed by the decisions above: the counts of scored onsets and offsets (`onsets_scored` and `offsets_scored`, which the results file already carries) are printed beside each median, and predictions per event are counted by the false speech-off rate.

### Reporting

- Results are per dataset only: no per-language results and no per-family headline (owner, 2026-11-04).
  Test-broad is the exception: one pooled number (owner, 2026-12-04).
- There is no macro average over English, German and French (owner, 2026-11-03).
- There is no unseen-language test; the thesis claims nothing about unseen languages (owner, 2026-11-04).
- The reference granularity is stated beside every number: aligned sources are pause-level after G = 200 ms, CallHome and Simsamu are turn-level ([0022](0022-frame-labels.md)), and the pooled Test-broad number mixes them. ClusterVAD (El Hajal and Magimai.-Doss 2026) has the lowest error on its pause-level references and the second-lowest on the turn-level ones, where pyannote is strongest and in domain (it is trained on those corpora). Its Figure 5 (Buckeye) isolates the granularity: ClusterVAD is ahead of every baseline while the reference keeps short pauses, and the neural systems converge as pauses shorter than a growing threshold are labelled speech. So the granularity can change a ranking.
- Aligned sources of `openvad-medium` are also reported at a second reference granularity, G = 0 (the word union),  as a secondary table ([0022](0022-frame-labels.md#gap-rule)) (owner, 2026-12-11). Labels are rasterised separately and predictions do not depend on them, so no prediction is rerun. CallHome and Simsamu stay turn-level.
- Test-broad also gets a breakdown into read sources (MLS, Common Voice, FLEURS, SWC, LibriVAD) and spontaneous sources (AMI, CallHome, VoxPopuli), beside the pooled number and not as a headline (owner, 2026-12-11). By kept hours ([0018](0018-datasets.md)) the read group is about 91 % and the spontaneous group about 9 %, so the pooled number is mostly read speech. VOiCES and Speech Commands are in neither group, and VoxPopuli's place in the spontaneous group is an assumption. Motivation: Sharon et al. 2026 train one end-of-turn detector on conversational and on single-turn data and get up to +0.45 F1 from the conversational data, with fewer false alarms at mid-turn pauses (on a private in-domain test set; the authors name domain and synthetic-speech confounds).

### Noise in the test audio

- The Picovoice benchmark mixes whole files from all 16 channels of 10 DEMAND environments (DKITCHEN, DWASHING, NFIELD, NPARK, NRIVER, OHALLWAY, OOFFICE, PSTATION, STRAFFIC, TCAR) into LibriSpeech `test-clean`. Its speech is held out. Four of the ten (DWASHING, NFIELD, OHALLWAY, TCAR) are train scenes of the [spec](../spec/dataset-construction.md#acoustic-mix-augmented-sources) and the other six are validation or test scenes, so Picovoice results are reported as partly seen noise (owner, 2026-11-18). For Big all ten are seen, through LibriVAD `medium` train; for Small and Medium the other six are not claimed unseen (owner, 2026-12-01).
- LibriVAD's City noise is cut from WHAM! by split: train from `tr`, validation from `cv`, test from `tt` ([0018](0018-datasets.md)). WHAM! `tt` never enters training, so the City test noise is unseen; `tr` is training noise ([spec](../spec/dataset-construction.md#acoustic-mix-augmented-sources)).
- LibriVAD `medium` test noise uses channels 15 and 16 of every DEMAND scene and its validation noise channels 13 and 14, while every tier trains on all 16 channels of the six train scenes ([spec](../spec/dataset-construction.md#acoustic-mix-augmented-sources)). So for every tier the LibriVAD part of Test-broad (and of validation) carries noise of those six train scenes and is seen noise there (owner, 2026-11-20, 2026-12-01). This is stated wherever LibriVAD results are reported.
- The LibriVAD paper calls Babble, SSN and Domestic noise unseen for its models. OpenVAD trains on all nine categories, so for OpenVAD they are seen noise, and this is stated wherever LibriVAD results are reported.

## Consequences

- Fearless Steps and Simsamu add a third kind of condition: native narrowband audio, not derived from the 16 kHz test set.
- Simsamu is small (61 recordings, 14 speakers) and simulated, so its bootstrap confidence intervals are wide; its turn labels favour systems that bridge short pauses.
- AVA-Speech results use 151 videos and cannot be compared one to one with papers that used all 160.
- LibriVAD paper numbers (the medium-model table is Table 11(a) in arXiv v2, Table 8(a) in v1) use the `small` test set, which is generated as well; `medium` test-clean is a superset of its speech files but mixes different noise segments.
- A comparison with Silero is only as fair as its protocol. Saidzoda et al. 2026 report F1 99.8 against 97.2 for Silero VAD 6.2.1 on isolated 630 ms segments, with labels from a pipeline that itself used Silero VAD, and say that this does not show a better detector on real calls. The harness feeds whole streams with the state reset per file and the same chunks to every system, and no label is made with Silero VAD ([forced-alignment note](../notes/forced-alignment.md)).

## Open questions

- What the 19 acoustic and 7 channel cells of Test-grid are, and how the channel cells map to the groups of [0021](0021-telephone-channel-simulation.md). Neither the tree nor git history defines them.
- Which Fearless Steps splits have public reference labels, and the official collar for Phase 4.
- Whether the DEMAND environment list above matches upstream Picovoice; the fetcher does not confirm it. The upstream README (pinned commit) says DEMAND has 18 environments and that recordings with distinct voice data are filtered out; it does not list which environments the benchmark uses.

## Deferred

- Scoring of Fearless Steps (AVA-Speech, Picovoice and Simsamu preparation and scoring, including AVA-Speech 16 kHz ffmpeg resampling, are built in `benchmarking/bench`), thresholds tuned on our dev split, per-`band` breakdowns, native 8 kHz rows and the OpenVAD adapters; the [benchmark harness spec](../spec/benchmark-harness.md) lists them under [Extensions](../spec/benchmark-harness.md#extensions-not-built) and [Deferred](../spec/benchmark-harness.md#deferred).
- Onset-latency evaluation under noisy labels (S4VAD 2026).

## References

- AVA-Speech 2018, S4VAD 2026
- kiloVAD (Bauer et al., Interspeech 2026, doi 10.21437/interspeech.2026-2523)
- LibriVAD (Stylianou et al., Computer Speech & Language 102, article 102043, doi 10.1016/j.csl.2026.102043; preprint arXiv 2512.17281)
- ClusterVAD (El Hajal and Magimai.-Doss 2026, arXiv 2611.33059)
- Skantze 2026, TurnBench (v1) can be solved without predicting turn-taking (arXiv 2612.05869)
- Sharon et al. 2026, The importance of speech genre for end-of-turn detector training (arXiv 2610.39742)
- Saidzoda et al. 2026, Tajik MarbleNet VAD (arXiv 2612.08287)
- RealtimeVAD README and CHANGELOG, version 0.1.1: <https://github.com/KoljaB/RealtimeVAD>
- Picovoice voice-activity-benchmark, commit `38351b25ba883d4ae414bd48e16e8d4999813edf`
- Fearless Steps Challenge Phase 4, scoring toolkit `aditya-joglekar/fs02_scoring_toolkit`
