# 0022: Frame labels for the dominant speaker

Status: Proposed

## Context

A voicebot must react to the caller, not to a television, a room full of people or someone talking next to the phone.
The training data mixes clean speech with noise, babble and competing talkers ([spec](../spec/dataset-construction.md#acoustic-mix-augmented-sources)) and runs it through simulated telephone channels ([0021](0021-telephone-channel-simulation.md)), so the labels must say what counts as speech after all of that.
Per-source labels are in the table of the [spec](../spec/dataset-construction.md#labels); the labelling tooling is in [0025](0025-alignment-labelling.md).

## Proposal

### What counts as speech

Only the dominant speaker is speech; babble and a competing talker are non-speech (owner, 2026-11-01).

### Frame classes

Every frame on the 10 ms grid is speech, non-speech or masked.
Masked is a formal third class that the loss ignores (owner, 2026-11-04); [0013](0013-bce-loss.md) notes the BCE loss mask.
It covers:

- SWC stretches that were never aligned, which are not labelled non-speech;
- CallHome's ±0.25 s around each turn boundary ([spec](../spec/dataset-construction.md#labels)).

### Gap rule

- Sources with word or phone timings: a gap between two aligned words shorter than G is speech, a longer gap is non-speech (owner, 2026-11-04).
- Turn-based sources (CallHome, Simsamu) use their turns as given (owner, 2026-11-04).
- G = 200 ms (owner, 2026-11-06), after Kretzschmar 2023: people notice pauses from about 200 to 250 ms, and labels running from the first to the last word made his model sluggish.
- G is a generator parameter, applied only when intervals are rasterised to the 10 ms grid, so a change of G never reruns the aligner. A G ablation is optional.
- The test split of `openvad-medium` is also rasterised at G = 0 (the word union) for the sources with timings, and the benchmark reports it as a secondary table beside the G = 200 ms one ([0020](0020-evaluation-benchmarks.md#reporting)) (owner, 2026-12-11). Reason: ClusterVAD (El Hajal and Magimai.-Doss 2026) has the lowest error on its pause-level references, which keep every non-speech interval of 0.2 s or more (the value of G), and the second-lowest on the turn-level ones, where pyannote is strongest and in domain; its Figure 5 shows the granularity effect alone, so the granularity can change a ranking. Silero VAD 6.3 claims to find 96 to 128 ms pauses 62 % of the time and 160 to 256 ms pauses 91 % (release notes, 2026-11-23); under G = 200 ms the shorter ones are labelled speech, so finding them costs a system false speech-off events ([0020](0020-evaluation-benchmarks.md#boundary-metrics)). Turn-based sources keep their turns.
- Audio decisions (the 20% coverage drop of [0025](0025-alignment-labelling.md), padding to 33% speech, the foreground side of the TIR over its active frames) use the word union at G = 0, so a G ablation changes labels and leaves audio bytes identical.
- A frame is masked if any mask covers it; otherwise it takes the majority class of its samples.

### Competing talker

Following Foreground VAD (Yang et al. 2026, arXiv 2609.19856):

- one to three competing-talker segments covering 10 to 50% of the utterance, at a TIR of 0 to 15 dB, the foreground RMS over its speech-active samples against the talker RMS over the samples its segments cover, so the talker's level does not fall with the coverage (owner, 2026-11-10);
- each with an RIR and a random low-pass between 1 and 4 kHz;
- talkers drawn from speakers disjoint from the dominant-speaker pool;
- tested at 9, 13 and 17 dB.

### Background false-alarm rate

- BG-FAR is the share of the `competing` frames labelled 0 (the competing talker speaks, the dominant speaker is silent) that a system calls speech (owner, 2026-12-04).
- P_miss on the dominant speaker is reported beside it: the share of the `competing` frames labelled 1, where both talkers speak, that a system misses (owner, 2026-12-04).
- A frame is `competing` when more than half of its 160 samples lie inside the competing-talker segments of its row.
  The whole segment counts as the competing talker speaking, pauses inside it included.
- The variant with a 6 dB margin, which needs each mix rendered again without the competing talker, is deferred (owner, 2026-12-04).

### Channel effects

- Labels are shifted by the codec delay table of [0021](0021-telephone-channel-simulation.md), after the padding offset.
- Room impulse responses are peak-aligned to zero, so reverberation adds no shift. The reverb tail after the speech offset is non-speech (owner, 2026-11-06).
- Decimator and interpolator together delay 4.125 ms at 67 taps, which rounds to 0 on the 10 ms grid. The train-time narrowband transform computes the shift from the coefficients, and a test asserts the result.
- A frame filled by packet-loss concealment keeps its label (proposed), except where the fill is silence: from 60 ms into a gap on and before the first received packet, training ignores the frame like a masked one (owner, 2026-12-22). That is about 0.2% of the frames ([0021](0021-telephone-channel-simulation.md)).
- Only training ignores these frames. The benchmark condition with packet loss keeps every label, because every system hears the same audio ([0020](0020-evaluation-benchmarks.md#conditions)).
- Comfort noise (CNG) comes with DTX, which is deferred ([0021](0021-telephone-channel-simulation.md#deferred)). When it returns, CNG is non-speech.

## Consequences

- RQ3: the reference VADs detect any speech, and AVA-Speech counts background speech as speech.
  BG-FAR is reported next to the usual metrics, and the task difference is stated wherever results are compared ([0020](0020-evaluation-benchmarks.md)).
- CallHome's turns of the two sides overlap and are used as given; what that means for the dominant-speaker task is open ([0018](0018-datasets.md#open-questions)).
- Labels depend on G, the delay table and the alignments, so all three are recorded in the generator manifest.

## Open questions

- Which frames of a long gap training ignores. As built: all from 60 ms on, where the fill is silent, speech and non-speech alike; that is 0.18% of the training frames. The alternative follows G: labels hold for the first 200 ms of a gap, then speech is masked and non-speech stays non-speech; that masks at most 0.02%. It would teach the model to hold speech through a silent hole of up to 200 ms, as it already does between words.
- Whether 9, 13 and 17 dB are our test levels or the paper's. No test pool in [0020](0020-evaluation-benchmarks.md) uses them, and 17 dB lies above the training range of 0 to 15 dB.
- Whether the gap rule also applies to LibriVAD's own labels, or they are used as they are. Proposed: as they are, per-sample `int16` labels reduced to 10 ms by majority.

## Deferred

- How the 6 dB margin enters is not defined.

## References

- Foreground VAD (Yang et al. 2026, arXiv 2609.19856)
- Kretzschmar 2023
- ClusterVAD (El Hajal and Magimai.-Doss 2026, arXiv 2611.33059)
- Silero VAD 6.3 release notes: <https://github.com/snakers4/silero-vad/releases/tag/v6.3>
