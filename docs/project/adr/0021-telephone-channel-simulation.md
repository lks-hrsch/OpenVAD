# 0021: Telephone channel simulation

Status: Proposed

## Context

[0009](0009-native-16khz-and-one-resampler.md) decides a native 16 kHz model trained with band-limited augmentation along the production narrowband path.
This record holds the channel chain.

- Production has more wideband than narrowband calls; the exact split is unknown (owner, 2026-11-04). It negotiates G.722 at 16 kHz or G.711 at 8 kHz over SIP ([build notes](../notes/build-and-hardware.md#production-audio)).
- Narrowband calls are G.711 at 8 kHz, almost always A-law, from the owner's analysis of production SIP traces.
  The caller's original path is not visible: a landline, or a mobile call (AMR-NB, AMR-WB or EVS, for example over VoLTE) transcoded to G.711 in the PSTN.
- The production agent upsamples narrowband calls from 8 kHz to 16 kHz before speech recognition.

## Proposal

### Chain per sample

[0018](0018-datasets.md#sources-and-treatment) sets which sources pass through this chain: the augmented ones. As-is sources skip the stored chain.
Everything stored is 16 kHz (owner, 2026-11-06); nothing is stored at 8 kHz. The narrowband step and packet loss run at train time.
The probabilities and ranges below are placeholders the owner may correct at the checkpoint of the [dataset construction spec](../spec/dataset-construction.md).

Stored chain:

1. Acoustic mix ([spec](../spec/dataset-construction.md#acoustic-mix-augmented-sources)).
2. Room, p = 0.5: a real room impulse response from BUT ReverbDB (CC BY 4.0, the stricter of two statements) or OpenSLR 28 (Apache-2.0 on its page, with RWCP's stricter research and development term kept) (owner, 2026-11-06; licence terms, owner, 2026-11-10). The 25 physical rooms are split by hash, 21/2/2, at least two each in validation and test (owner, 2026-11-10), and the response is peak-aligned to zero, so it adds no label shift.
3. Handset, p = 0.7: high-pass 100 to 300 Hz, low-pass 3.4 to 7 kHz, two peaks of ±6 dB.
4. AGC, p = 0.5: target −26 to −16 dBFS, attack 5 to 20 ms, release 100 to 500 ms.
5. Soft clipping, p = 0.15: drive 3 to 12 dB.
6. Classical phone noise suppression, p = 0.3: Wiener filter or spectral subtraction with scipy.
7. Stored codec leg, with the shares below. Shares and bitrates are placeholders until the gateway log query has run.

| Codec | Share | Bitrate | Path | `band` |
| --- | --- | --- | --- | --- |
| None | 40% | | | `wide` |
| G.722 | 30% | 64 kbit/s | ffmpeg | `wide` |
| AMR-WB | 15% | 6.6 to 23.85 kbit/s | ffmpeg | `wide` |
| Opus | 5% | 12 to 32 kbit/s | ffmpeg | `wide` |
| AMR-NB | 10% | 4.75 to 12.2 kbit/s | decimate, ffmpeg, interpolate | `narrow_leg` |

- "None" concerns the codec stage only; it is not the "Clean" acoustic condition of the [spec](../spec/dataset-construction.md#acoustic-mix-augmented-sources).
- Every 8 and 16 kHz conversion uses the OpenVAD resampler (owner, 2026-11-04).
- The `band` column of the sample row says what the train-time step does. CallHome's mirror holds 8 kHz telephone audio in 16 kHz files; it is stored unchanged with `band = narrow_native`.

Train-time narrowband (owner, 2026-11-06):

| `band` | Behaviour |
| --- | --- |
| `wide` | with probability `p_narrow`: decimate, G.711, interpolate |
| `narrow_leg` | always: decimate, G.711, interpolate, because the AMR-NB caller leg always reaches the network through G.711 |
| `narrow_native` | nothing |

- The narrowband step is not stored: it costs little in training, and a filter change does not force a rebuild of the wideband samples.
- `p_narrow` is a training parameter with default 0.35, a placeholder. The gateway log query of the [build notes](../notes/build-and-hardware.md#open-questions) does not block construction.
- It applies to every `wide` sample, as-is sources included; the `treatment` column lets training exclude them.
- G.711 is A-law in 90% and μ-law in 10% of the draws (proposed; see Open questions).
- Validation and test draw with a seed derived from `sample_id`, so scoring is repeatable. The scoring conditions are in [0020](0020-evaluation-benchmarks.md).
- Decimator and interpolator together delay 4.125 ms at 67 taps, which rounds to 0 on the 10 ms grid. The transform computes the shift from the coefficients, and a test asserts the result.

A training can leave the narrowband step out for every sample (`--no-phone-line`, off by default) to be compared with one that has it (proposed). Rows with a stored codec leg keep it, and `narrow_leg` rows keep the narrow band of theirs, so the comparison is about the train-time step and not about every trace of a telephone. Validation keeps the step. Packet loss and the line settings below need it, so each of them is refused together with `--no-phone-line`.

Train-time packet loss (proposed):

- For a training with packet loss (`packet_loss=True`, off by default), the data loader runs the narrowband step and packet loss with concealment as one step, `apply_channel` in `openvad_train.dataset.packet_loss`. Nothing of it is stored.
- Packet loss with concealment is part of the simulation; DTX, CNG and EVS stay deferred (owner, 2026-12-22).
- It is applied to decoded audio at train time, not in the bitstreams of the stored set, and `narrow_native` is left alone (owner, 2026-12-22).
- Packets are 20 ms. The loss pattern is a two-state Gilbert model: the Gilbert-Elliott model with no loss in the good state and every packet lost in the bad one. A burst ends after 1 s at the latest, which at the longest mean below changes one burst in 150,000. Each sample draws its rate and its mean burst length (owner, 2026-12-22):

  | Number | Value | Basis |
  | --- | --- | --- |
  | Samples that draw no loss | 50% | measured: about half of the Skype calls lose at most 0.05% of the whole call, 31.6% nothing at all (Jiang et al. 2016); 44% of the video traces to homes lose nothing (Ellis et al. 2014) |
  | Loss rates | 1, 3, 5, 10, 20% | design choice, covering the measured range |
  | Their shares among the samples that draw a loss | 35, 25, 20, 12, 8% | chosen so that 20% of all samples draw a rate above 3% and 10% one above 8%, as published for the loss in Google Duo calls (2020), late packets included; the split between 1 and 3% and between 10 and 20% is a design choice |
  | Short bursts, by loss rate | 1.08, 1.14, 1.20, 1.28, 1.49 packets on average | fitted to the training traces of the 2022 challenge (Diener et al. 2022), see below; Jiang and Schulzrinne 2000 measured 1.1 to 1.8 (30 ms packets in five of six traces) |
  | Long bursts, by loss rate | 2.51, 3.05, 3.41, 4.15, 4.72 packets on average | the same fit |
  | Share of the samples with short bursts, by loss rate | 69, 62, 59, 57, 65% of those that draw a loss, long ones in the others | the same fit (owner, 2026-12-22) |

  A 4 s sample has only 200 packets, so 55% of them lose nothing, 23% lose more than 3% and 9% more than 8%.
  The sources are Internet calls, probes and video; no measurement of SIP trunks was found.
  The mix is harder than the whole-call averages of Skype, on purpose: 20% of the samples draw a rate above 3% and 10% one above 8%, against 6.5% of the Skype calls above 3% and 1.9% above 10%.
- The bursts are fitted to the training archive of the 2022 challenge, for the trainings after those of hypothesis 1 ([0004](0004-project-scope.md)); the loss rates and their shares stay, and the split into short and long bursts is the fitted one (owner, 2026-12-22). The blind set and the 2024 sets are never fitted on. `packet_loss_fit.py` reads the loss flags of the 23,184 training clips, fits the 18,395 that lose up to 30% and writes the numbers with their provenance to `packet_loss_bursts.json`; the traces are never committed.
  Proposed: per bin of the loss rate, two kinds of calls, each a two-state chain with its own mean burst. Log-likelihood per clip on the half of the clips that the fit has not seen (higher is better), and the share of bursts longer than 120 ms:

  | Loss rate of the bin | One chain | Gilbert-Elliott | Two chains | Bursts above 120 ms: traces, one chain, two chains |
  | --- | --- | --- | --- | --- |
  | up to 2% | -25.9 | -25.7 | -25.1 | 1.2, 0.0, 0.9% |
  | 2 to 4% | -59.1 | -58.7 | -56.2 | 2.1, 0.1, 1.7% |
  | 4 to 7.5% | -92.5 | -91.7 | -87.2 | 2.7, 0.3, 2.5% |
  | 7.5 to 15% | -147.5 | -146.2 | -135.3 | 3.3, 0.9, 3.4% |
  | 15 to 30% | -232.4 | -229.4 | -215.6 | 3.7, 1.3, 3.6% |

  One chain per bin has almost no long bursts, and a Gilbert-Elliott chain repairs little of that, so the clips of the archive differ in kind and the simple chain stays within a kind. The lead of two chains over one is 9 to 22 times its 95% interval over clips, which takes clips of one call as independent. For a speech recogniser a fitted Gilbert model came close to real loss (94.7% against 94.4% accuracy on the worst GSM channel, Milner and James 2004).
  Limits: the archive holds 10 s segments with a loss, drawn in strata of longest burst and loss rate; the paper names no split, and the training clips have the blind set's proportions (52, 32 and 16% with a longest burst up to 120, 320 and 1,000 ms). It therefore holds more long bursts than normal calls, in the shares and in the means, and training draws them on purpose, like the loss rates: 11% of the 4 s samples with loss have a burst over 120 ms (18% of 10 s samples). That long bursts exist is no artefact of the strata: a chain with a mean of 1.6 packets exceeds 320 ms once in 6.5 million bursts. In the traces losses also cluster beyond the bursts: at 4 to 7.5% loss 48% of the gaps between bursts are longer than 200 ms, against 62% in the model. A clip of 10 s that loses 2% has at most 10 lost packets, so the long bursts at the low rates come out too short: in a control run, calls drawn with 1.2 or 1.4 and 4.5 packets (60% the short kind), at the traces' loss rates or log-uniform from 0.2 to 40%, 10 s long and fitted per bin, gave the 4.5 packets back as 2.7 to 3.0 at 1% and as 3.9 to 4.5 at 3%. The fit reads the burst lengths alone, not the gaps, so its share and means are not those that make the traces most likely under chains drawn at a given loss rate, as training draws them.
- Loss sits on the last leg only: on the 8 kHz signal after G.711 and before interpolation for a sample on the narrowband path, on the 16 kHz signal for a `wide` sample that stays wideband. `narrow_native` samples are real calls and are not touched.
- Concealment on either path is pitch repetition in the manner of ITU-T G.711 Appendix I, written from a description of the behaviour. It adds no delay. The fill of a gap keeps its level for 10 ms and reaches zero at 60 ms, and the next received packet is cross-faded in over 4 ms.
  Pitch periods of 5 to 15 ms, the fall by 20% per 10 ms and the silence after 60 ms are those of the appendix. It differs on purpose: the appendix holds its output back by 3.75 ms and repeats more periods the longer a gap lasts. No conformance is claimed.
- Losing packets of decoded audio is exact for G.711 only, which decodes every sample by itself. A G.722 decoder keeps a state that drifts from the encoder's during a gap and takes time to recover; the simulation leaves that out, and it stands in for the G.722 leg with the 16 kHz signal. The stored AMR and Opus legs lose nothing.
- Proposed second concealment: zeros in place of the lost packets, for receivers that conceal nothing. It joins the training only once the open question on what the production SIP stack does with a missing packet is answered (owner, 2026-12-22).
- Not planned: a random offset between packets and labels, because the model's frames of 16 ms already meet the 20 ms packets at five different offsets.
- Training, and only training, ignores the frames that concealment fills with silence, from 60 ms into a gap on and before the first received packet (owner, 2026-12-22). `apply_channel` returns them; every other concealed frame keeps its label ([0022](0022-frame-labels.md#channel-effects)).
- Validation and test keep `apply_narrowband`, so they carry no packet loss and their scores stay comparable between trainings with and without it. Loss is evaluated by its own benchmark condition ([0020](0020-evaluation-benchmarks.md)), whose rate of 5% is a design choice (proposed).

Train-time line settings (proposed): a training can add a gain, line noise and a low-pass in front of the narrowband step (`apply_line` in `openvad_train.train.line`). All three are off by default, and none touches `narrow_native`, validation or test. The gain applies to every sample but `narrow_native`, also to a `wide` one that skips the narrowband step; line noise and low-pass apply only on the narrowband path. A gain without line noise turns more of a quiet background into digital silence in G.711, so the two belong together.

Train-time loudness (proposed): a training can give every sample, `narrow_native` included, one gain drawn uniformly from -30 to 10 dB as the last step, clipped to full scale (`--loudness`, off by default, never in validation or test, also allowed with `--no-phone-line`). It stands for the level at which a device hands over the audio, an attenuation behind the decoder, so it does not pass G.711; a quiet caller, whom G.711 quantises at the low level, stays with `--gain`, the level inside the simulated call, in front of the narrowband step and on every sample but `narrow_native`. At the upper end it is mostly overdrive: of the raw 4 s train crops, about 9% get a clipped sample over the whole range and about 65% at 10 dB. Measured on Small (log-mel, GRU, three seeds each, AUC on the first 4 s of the validation clips): on audio 30 dB quieter 0.965 to 0.967 with it and 0.938 to 0.946 without, 50 dB quieter 0.947 to 0.960 and 0.866 to 0.906, and about 0.0025 lower at the original level.

Train-time upsampling filters (an option, off by default: owner, 2026-12-27): a training can give every narrowband sample, `narrow_native` included, the band above 4 kHz of another upsampling filter than ours (`--upsampling`, never in validation or test, refused with `--no-phone-line`). `apply_upsampling` in `openvad_train.train.line` lowers that band by 0 to 100 dB, over an edge of 100 to 600 Hz that ends between 4 and 4.4 kHz, and rounds half of the samples to int16 behind it. It runs behind the narrowband step and in front of the loudness. The reason: our interpolator leaves the mirror image of the speech above 4 kHz (its half-band filter is at -6 dB at 4 kHz and reaches its stopband of -73.3 dB only at 4.5 kHz), and a model whose simulated narrowband calls all came through ours needs it, while production upsamples with libsamplerate `sinc_best` ([0009](0009-native-16khz-and-one-resampler.md)).

The table is a one-off measurement. It decides nothing; a benchmark condition with `sinc_best` does (Open questions), so its script is not committed.

- Trainings and measurement are at commit 69233023 (pull request #26).
- The trainings are on Medium (log-mel, GRU, packet loss and loudness on, 50,000 steps), without and with `--upsampling`, three seeds each; a number is the mean over the seeds, each with its checkpoint of the best validation AUC.
- All clips of the measurement are from the Small tier's validation split, which every tier validates on (`openvad_train.train.cache`). The test audio is 300 wide clips longer than 2 s (drawn with seed 0), taken as stored for the 16 kHz row. The real calls are the split's 62 `narrow_native` clips, cut from 55 calls and taken as stored.
- For the 8 kHz and telephone rows our resampler decimates the test clips to 8 kHz and the filter of the row brings them back, for telephone audio behind G.711 A-law. Alkove's filter is the middle 49 taps of the impulse response of Alkove's resampler. `sinc_best` is libsamplerate through its Python binding `samplerate` (version not recorded), with no headroom in front of it, and int16 means that its output is rounded to int16.
- With the delay of the filters removed, AUC and F1 are pooled over the model's 16 ms frames of whole clips, not over the 10 ms grid of the benchmarks. F1 is at the threshold that is best on 300 other wide clips, half of them the original 16 kHz audio, half telephone audio with our filter.

| Audio | Upsampling filter | AUC without | AUC with | F1 without | F1 with |
| --- | --- | --- | --- | --- | --- |
| 16 kHz | none | 0.9814 | 0.9813 | 0.9116 | 0.9085 |
| 8 kHz | ours | 0.9780 | 0.9771 | 0.9010 | 0.8973 |
| 8 kHz | Alkove's | 0.9735 | 0.9751 | 0.8868 | 0.8932 |
| 8 kHz | `sinc_best` | 0.9154 | 0.9760 | 0.6630 | 0.8952 |
| 8 kHz | `sinc_best`, int16 | 0.9086 | 0.9778 | 0.7338 | 0.8994 |
| Telephone | ours | 0.9784 | 0.9773 | 0.9048 | 0.8977 |
| Telephone | Alkove's | 0.9757 | 0.9759 | 0.8958 | 0.8945 |
| Telephone | `sinc_best` | 0.9186 | 0.9760 | 0.6549 | 0.8957 |
| Telephone | `sinc_best`, int16 | 0.9222 | 0.9773 | 0.7413 | 0.8986 |
| Real calls | the mirror's, unknown | 0.9247 | 0.9208 | 0.9751 | 0.9709 |

By the rule written before the runs the option works: F1 with `sinc_best` had to stay less than 0.02 below F1 with our filter for every seed, and the largest gap is 0.0065. It is not free: mean F1 was allowed to fall by 0.005 on 16 kHz audio and on 8 kHz and telephone audio with our filter. It falls by 0.0031 and 0.0037 on the first two and by 0.0071 on telephone audio with our filter, which exceeds the limit. On the real calls AUC is lower for every seed, by 0.003 to 0.005; F1 says little there, because 95% of their frames are speech.

### Tools

- G.711 is a numpy lookup table in `training/`. The engine has no user for it, so it stays out of `openvad-core`, which ships in the wheel.
- AMR-NB, AMR-WB, Opus and G.722 come from ffmpeg, run as an external tool: `libopencore-amrnb`, `libvo-amrwbenc`, `libopus` and the native `g722`.
  The ffmpeg build flags are recorded with every generated set.
  A plain ffmpeg lacks the two AMR libraries, so construction needs a build with them and fails early without it. The Nix shells' ffmpeg 8.1.3 has both ([dataset construction spec](../spec/dataset-construction.md#constraints), [data/README.md](../../../data/README.md#ffmpeg-for-dataset-construction)).
- Each codec's delay is measured once by cross-correlation and stored as a fixed table; the frame labels use it.
- EVS only through the 3GPP reference code (TS 26.442 or 26.443), fetched at build time and never vendored, and only once its licence is checked.
  Until then EVS is left out, and the other caller legs remain.
- No GNU General Public License code is linked into the release.
  The ITU-T STL runs only from outside the repo.
  Spotify Pedalboard (GNU General Public License 3.0) is not used.

## Consequences

- Each codec's delay is measured once by cross-correlation and stored as a fixed table, which the frame labels use ([0022](0022-frame-labels.md)).
- The generator needs ffmpeg with the listed libraries; the build flags are part of every manifest.
- Stored sizes do not depend on the narrowband share, because everything is stored at 16 kHz.
- The AMR-NB leg is the only stored narrowband path; if AMR does not round-trip through ffmpeg with a measured delay, the AMR legs are dropped and reported.

## Open questions

- Whether the final model trains with `--upsampling`. The numbers above come from validation clips, so a benchmark condition with `sinc_best` decides it (owner, 2026-12-27).
- What the production SIP stack does with a missing packet: silence, repetition, its own concealment, or closing the gap. The last one shortens the audio, so labels would move with it; neither training nor the benchmark simulates that. The owner checks it.
- The mix: the shares of the stored codecs and `p_narrow`, including G.722 for customer-PBX trunks, but not the G.711 A-law and μ-law split of narrowband calls (next question). They stay placeholders until the gateway log query in the [build notes](../notes/build-and-hardware.md#open-questions) has run.
- Whether the 90/10 G.711 split holds. "Almost always A-law" supports the direction, but no source gives the numbers; the same query should show PCMA against PCMU.
- Which codecs production has enabled, and the share of mobile callers.
- Whether the wideband group (AMR-WB, Opus) should stay wider than the production path, where only G.722 is wideband over SIP ([build notes](../notes/build-and-hardware.md#production-audio)).
- Whether EVS is feasible: the licence of the 3GPP reference code is not yet checked (its archive sits behind a bot check).

## Deferred

- Packet loss on the caller leg (proposed): that leg's codec is part of the stored audio, so loss there needs a rebuild.
- Each codec's own packet-loss concealment. Whether ffmpeg exposes it for AMR-NB, AMR-WB and G.722 is open.
- DTX and CNG: they need per-frame flags from the codec bitstream that are unverified through ffmpeg (proposed).
- A real-channel test set recorded through the production SIP path.
- Echo of the bot's prompt for barge-in.

## References

- Jiang et al. 2016, VIA: Improving Internet Telephony Call Quality Using Predictive Relay Selection: <https://www.cs.cmu.edu/~junchenj/via.pdf>; the shares are read from its Figure 2b
- Ellis et al. 2014, A two-level Markov model for packet loss in UDP/IP-based real-time video applications targeting residential users: <https://eprints.gla.ac.uk/95639/1/95639.pdf>; its bursts count video packets 1 to 10 ms apart, so they say nothing about bursts of 20 ms voice packets
- Google 2020, Improving Audio Quality in Duo with WaveNetEQ: <https://research.google/blog/improving-audio-quality-in-duo-with-waveneteq/>
- Diener et al. 2022, INTERSPEECH 2022 Audio Deep Packet Loss Concealment Challenge (arXiv 2204.05222). The bursts are fitted to the loss flags of its training archive (<https://github.com/microsoft/PLC-Challenge>; the file and its licence state are in [data/README.md](../../../data/README.md#datasets-and-licences))
- Milner and James 2004, An Analysis of Packet Loss Models for Distributed Speech Recognition: <https://www.isca-archive.org/interspeech_2004/milner04_interspeech.pdf>
- Jiang and Schulzrinne 2000, Modeling of Packet Loss and Delay and Their Effect on Real-Time Multimedia Service Quality: <https://www.cs.columbia.edu/~hgs/papers/Jian0006_Modeling.pdf>
