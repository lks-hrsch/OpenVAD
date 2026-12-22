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
- Packets are 20 ms. The loss pattern is a two-state Gilbert model: the Gilbert-Elliott model with no loss in the good state and every packet lost in the bad one. Each sample draws its rate and its mean burst length (owner, 2026-12-22):

  | Number | Value | Basis |
  | --- | --- | --- |
  | Samples that draw no loss | 50% | measured: 49.5% of Skype calls lose at most 0.05% (Jiang et al. 2016), 44% of the video traces to homes lose nothing (Ellis et al. 2014) |
  | Loss rates | 1, 3, 5, 10, 20% | design choice, covering the measured range |
  | Their shares among the samples that draw a loss | 35, 25, 20, 12, 8% | chosen so that 20% of all samples draw a rate above 3% and 10% one above 8%, as published for the loss in Google Duo calls (2020), late packets included; the split between 1 and 3% and between 10 and 20% is a design choice |
  | Short bursts | 1.4 packets on average | measured: 1.37 in the Teams clips without a burst above 120 ms (Diener et al. 2022), about 1.4 (Ellis et al. 2014), 1.1 to 1.8 (Jiang and Schulzrinne 2000) |
  | Long bursts | 4.5 packets on average | measured in a selected subset: 4.55 in the Teams clips with a burst above 320 ms (Diener et al. 2022) |
  | Short against long | 90 to 10% of the samples that draw a loss | design choice; that long bursts are rare is measured (99% of the bursts have at most 4 packets, Ellis et al. 2014) |

  A 4 s sample has only 200 packets, so 56% of them lose nothing, 23% lose more than 3% and 9% more than 8%.
  The sources are Internet calls, probes and video; no measurement of SIP trunks was found.
- Loss sits on the last leg only: on the 8 kHz signal after G.711 and before interpolation for a sample on the narrowband path, on the 16 kHz signal for a `wide` sample that stays wideband. `narrow_native` samples are real calls and are not touched.
- Concealment on either path is pitch repetition in the manner of ITU-T G.711 Appendix I, written from a description of the behaviour. It adds no delay. The fill of a gap keeps its level for 10 ms and reaches zero at 60 ms, and the next received packet is cross-faded in over 4 ms.
- Training, and only training, ignores the frames that concealment fills with silence, from 60 ms into a gap on and before the first received packet (owner, 2026-12-22). `apply_channel` returns them; every other concealed frame keeps its label ([0022](0022-frame-labels.md#channel-effects)).
- Validation and test keep `apply_narrowband`, so they carry no packet loss and their scores stay comparable between trainings with and without it. Loss is evaluated by its own benchmark condition ([0020](0020-evaluation-benchmarks.md)), whose rate of 5% is a design choice (proposed).

Train-time line settings (proposed): a training can add a gain, line noise and a low-pass in front of the narrowband step (`apply_line` in `openvad_train.train.line`). All three are off by default, and none touches `narrow_native`, validation or test. The gain applies to every sample but `narrow_native`, also to a `wide` one that skips the narrowband step; line noise and low-pass apply only on the narrowband path. A gain without line noise turns more of a quiet background into digital silence in G.711, so the two belong together.

Train-time loudness (proposed): a training can give every sample, `narrow_native` included, one gain drawn uniformly from -30 to 10 dB as the last step, clipped to full scale (`--loudness`, off by default, never in validation or test, also allowed with `--no-phone-line`). It stands for the level at which a device hands over the audio, an attenuation behind the decoder, so it does not pass G.711; a quiet caller, whom G.711 quantises at the low level, stays with `--gain`, the level inside the simulated call, in front of the narrowband step and on every sample but `narrow_native`. At the upper end it is mostly overdrive: of the raw 4 s train crops, about 9% get a clipped sample over the whole range and about 65% at 10 dB. Measured on Small (log-mel, GRU, three seeds each, AUC on the first 4 s of the validation clips): on audio 30 dB quieter 0.965 to 0.967 with it and 0.938 to 0.946 without, 50 dB quieter 0.947 to 0.960 and 0.866 to 0.906, and about 0.0025 lower at the original level.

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

- Jiang et al. 2016, VIA: Improving Internet Telephony Call Quality Using Predictive Relay Selection: <https://www.cs.cmu.edu/~junchenj/via.pdf>; the 49.5% is read from its Figure 2b
- Ellis et al. 2014, A two-level Markov model for packet loss in UDP/IP-based real-time video applications targeting residential users: <https://eprints.gla.ac.uk/95639/1/95639.pdf>; the mean burst is estimated from its Figure 3
- Google 2020, Improving Audio Quality in Duo with WaveNetEQ: <https://research.google/blog/improving-audio-quality-in-duo-with-waveneteq/>
- Diener et al. 2022, INTERSPEECH 2022 Audio Deep Packet Loss Concealment Challenge (arXiv 2204.05222); the burst lengths are computed from the loss flags of its blind set, which is stratified and so biased towards long bursts
- Jiang and Schulzrinne 2000, Modeling of Packet Loss and Delay and Their Effect on Real-Time Multimedia Service Quality: <https://www.cs.columbia.edu/~hgs/papers/Jian0006_Modeling.pdf>
