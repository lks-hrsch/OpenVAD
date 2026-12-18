# 0018: Datasets

Status: Open

## Context

Data must be public and reproducible ([0004](0004-project-scope.md)).
This record is the overview of the training data: every public source OpenVAD can use and its role, the languages, the splits, speaker identity and the nested tiers.
[0028](0028-small-tier.md) and [0029](0029-medium-tier.md) are the records of the Small and Medium tiers, [0021](0021-telephone-channel-simulation.md) defines the channel chain, [0022](0022-frame-labels.md) what counts as speech, [0025](0025-alignment-labelling.md) the forced-alignment labels and [0020](0020-evaluation-benchmarks.md) the test sets and benchmarks.
The build is in the [dataset construction spec](../spec/dataset-construction.md); per-source facts, counts and the table of languages are in [`docs/project/notes/datasets.md`](../notes/datasets.md), fetch details and licences in [`data/README.md`](../../../data/README.md).
Licences are recorded for every source but do not keep it out of training, and [0024](0024-training-data-licence-policy.md) limits which machines may render and train on them.

## Findings

### Terms

- **Indexed hours**: the audio of every clip that `index` lists for the full build `openvad-v1`, in all three splits, before the speaker cap and the alignment rules. **Kept hours**: those that survive every rule of this record and of [0025](0025-alignment-labelling.md): the 8 h speaker cap, the failure-rate bar, the drop rules and the 32 ms clip floor.
- The bar is 1% (owner, 2026-11-27): a source and language pair is left out when more than 1% of its clips sent to MFA fail alignment.
- **Sample hours**: the length of the samples built from the kept hours. Augmented sources (Common Voice, MLS, SWC, FLEURS) pad single utterances to about 33% speech, so one kept hour gives about two sample hours; as-is sources keep their length ([0028](0028-small-tier.md)). Tier sizes are in sample hours (owner, 2026-11-27).

### Sources and treatment

The sources and their treatment (owner, 2026-11-03):

| Source | Treatment |
| --- | --- |
| Common Voice 27.0, MLS, FLEURS, SWC | augmented (noise at a range of SNRs) and through the telephone channel of [0021](0021-telephone-channel-simulation.md); MLS as FLAC, so that this chain is the only codec stage |
| LibriVAD `medium`, NonConcat and Concat | as generated upstream, the unmodified build at the pinned revision (owner, 2026-11-01): train, validation and test splits (owner, 2026-11-06) |
| VoxPopuli (transcribed part), AMI (individual headsets), Speech Commands | unmodified |
| CallHome | unmodified: no added noise and no simulated channel; it stays at 16 kHz with its 8 kHz content (proposed), so `band = narrow_native` and training adds no narrowband step |
| VOiCES | unmodified (owner, 2026-11-04); it counts as 2.62 h of unique English speech, and its re-recordings are far-field audio outside that count (owner, 2026-11-04) |

- Of LibriVAD `small` only the test split is used, as an independent benchmark row ([0020](0020-evaluation-benchmarks.md)), and nothing trains on `small` train (owner, 2026-12-01).
  No tier takes `small`, because it re-mixes the same LibriSpeech utterances as `medium` (owner, 2026-11-27).
- Labels: the [spec](../spec/dataset-construction.md#labels) has them per source, MFA alignments for the sources without timings ([0025](0025-alignment-labelling.md)) and their own timings or turns for the others. The gap rule of [0022](0022-frame-labels.md) applies to sources with word or phone timings; turn-based sources (CallHome, and Simsamu as a benchmark) use their turns as given (owner, 2026-11-04). Masked frames are a third frame class that the loss ignores ([0013](0013-bce-loss.md)) (owner, 2026-11-04).

### Speech sources

Pool total, of a full plan with every pair over the bar taken out (the plan configurations are in the [notes](../notes/datasets.md#hours-per-source)): 29,289.8 indexed hours, 16,741.8 kept hours, 31,189.0 sample hours, 52 languages with kept audio; English is 27.1% of the kept hours and the five largest languages 62.3%.
Common Voice gives 75.2% of the kept hours, then LibriVAD `medium` 7.9%, VoxPopuli 5.6%, MLS 4.2%, AMI 2.4%, SWC 2.4%, FLEURS 1.2%, CallHome 0.6%, VOiCES 0.5% and Speech Commands 0.2%; the [notes](../notes/datasets.md#hours-per-source) have the hours per source and the [table of languages](../notes/datasets.md#language-table) those per language and source.

- Kept 0, by reason:
  - Abkhaz is left out of every source (owner, 2026-11-21).
  - Six pairs are held out of the full build for failure rates over the bar on a calibration sample (owner, 2026-11-21): VoxPopuli Italian (10.64%), FLEURS Bulgarian (5.19%), Bengali (6.69%), Welsh (11.97%), Hungarian (17.32%) and Cantonese (5.67%). A failing pair is excluded unless ready-made TextGrids of proven high quality exist for it; none qualifies ([0025](0025-alignment-labelling.md#quality-bar-and-hand-check)).
  - FLEURS Kazakh does not calibrate: too few of its clips pass the fixed rules.
  - Over the bar in the full build's alignment: FLEURS Spanish 11.80%, Mongolian 4.99%, Kyrgyz 4.58%, Bosnian 2.13%, Greek 2.01%, Russian 1.33%, Tamil 1.27%, Romanian 1.19%, Dutch 1.10%, Uzbek 1.09%; VoxPopuli Croatian 3.80%, Spanish 1.56%, Polish 1.02%; MLS Dutch 2.94%, Polish 2.00%, Spanish 1.71%; Common Voice Mandarin (mainland) 1.65%.

### Noise, rooms and benchmarks

- Noise: DEMAND (16-channel recordings of 18 scenes), the noise part of MUSAN and WHAM! noise, which is City noise: `tr` trains, `cv` is dev and `tt` is test only and never trains; LibriVAD's City noise is cut from the same WHAM! splits. How they are split and mixed is under [acoustic mix](#acoustic-mix).
- Room impulse responses: BUT ReverbDB and the real RIRs of OpenSLR 28 feed the room step of [0021](0021-telephone-channel-simulation.md) (owner, 2026-11-06). The 25 rooms of both are split by a hash of the room, so no room is in two splits. BUT's release says Apache-2.0 beside CC BY 4.0, and the RWCP part of OpenSLR 28 is "research and development use only" (OpenSLR 13): the stricter term is kept for both (owner, 2026-11-10).
- Benchmarks, never trained on and defined in [0020](0020-evaluation-benchmarks.md): AVA-Speech (151 videos), Fearless Steps Phase 4 (not fetched, registration), the Picovoice voice-activity-benchmark (LibriSpeech with DEMAND noise), and the test splits of LibriVAD `medium` and, as an independent row, `small` (owner, 2026-12-01). Simsamu is the benchmark of the target domain: 61 French telephone calls, 3.22 h annotated; only the caller side is a telephone channel; 8 kHz condition (owner, 2026-11-01).

### Languages

- Languages are those whose speech events already exist as labels, or that the Montreal Forced Aligner (MFA) can label with a pretrained model (`*_mfa`, `*_cv` or VoxCommunis) (owner, 2026-11-03). Catalan has the self-trained model of [0025](0025-alignment-labelling.md).
- Persian, Urdu, Meadow Mari, Arabic, Laz, Kabardian, Adyghe and Puno Quechua have no MFA model and are left out (owner, 2026-11-03).
- No language is held out: everything MFA can label is trained on, including Korean, Vietnamese, Kazakh and Hausa (owner, 2026-11-04). Abkhaz is the exception ([Speech sources](#speech-sources)), and single source and language pairs fail the bar.
- There is no unseen-language test and no per-language score table, so the thesis claims nothing about unseen languages; the owner expects a VAD to be language independent (owner, 2026-11-04).
- There is no minimum share of non-Indo-European speech (owner, 2026-11-03).

### Cap and quotas

- At most 8 h per speaker in each dataset, so no speaker dominates a source (owner, 2026-11-24), to ensure speaker diversification and no overfitting (owner, 2026-11-06).
- There are no quotas per source or language in the pool for now (owner, 2026-11-04). Each tier has a target per language, shared over its sources ([Tiers](#tiers)).

### Splits

- `index` gives each clip a source's official split where it has one, otherwise about 10% each (owner, 2026-11-03). The [notes](../notes/datasets.md#split-separation) say what separation each source guarantees.
- `plan` then re-splits each language to roughly 80/10/10 of its sample hours (owner, 2026-11-24), because the official dev and test of Common Voice and FLEURS have a fixed size per language: on the upstream splits Catalan is 97/1/1 and Bulgarian 38/23/39. Only whole speakers move (the [spec](../spec/dataset-construction.md#3-plan-every-draw-no-audio) has the algorithm), so every separation holds and the shares are approximate; LibriVAD, VOiCES and FLEURS never move.
  - Accepted (owner, 2026-11-24): tiny languages (under 50 sample h in the whole build) whose speakers are too big for the deficit stay more than 1 point off 80/10/10, and part of Catalan's validation and test comes out of Common Voice train, which trained the `ca_openvad` aligner ([0025](0025-alignment-labelling.md)), so a model that saw its audio labels it; this is not re-aligned.
- LibriSpeech is the source of LibriVAD and Picovoice only and is never read directly (`dev-clean` and `test-clean`: owner, 2026-11-03), so `dev-clean` and `test-clean` reach validation and test through LibriVAD only and never train (owner, 2026-11-06).
- Reserved speakers: 5% of the speakers of each language, at least one, on train and on dev and test separately, feed babble and competing talkers only and are never foreground (proposed). FLEURS has no speaker IDs and reserves nothing. A language with under 50 speakers draws babble from any language.
- Per source:
  - Common Voice: official dev and test; train is every validated clip whose speaker is in neither (owner, 2026-11-03).
    The same speaker ID can be in validation of one language and test of another, because the official dev and test are per locale (owner, 2026-11-14; a known limitation, see the [notes](../notes/datasets.md#common-voice)); the speaker identity rule below makes these two speakers, and `verify` counts them as a note.
    Within one language, validation and test must be speaker-disjoint, and `verify` reports an overlap as a problem (owner, 2026-11-18). Cantonese (`yue`) has 17 speakers in both, who are re-split: each moves whole into the split where it has more clips, ties to test (owner, 2026-11-20).
  - MLS, AMI and FLEURS take the official splits; SWC is split 80/10/10 by reader and by aligned hours, and CallHome 80/10/10 by call.
  - Speech Commands: official; test is `testing_list.txt` (11,005 clips), not the separate 4,890-clip test set (owner, 2026-11-03). VoxPopuli: our own 80/10/10 by speaker ID, because the official splits share speakers; rows with `speaker_id` `None` go to train only (owner, 2026-11-03).
  - LibriVAD: train is its `medium` train split; validation is `medium` val generated from `dev-clean`; test is `medium` test from `test-clean`, as generated, and still the benchmark of [0020](0020-evaluation-benchmarks.md). Validation and test are never trained on (owner, 2026-11-06).
  - VOiCES speakers come from LibriSpeech, which sets their split (owner, 2026-11-03): the 12 from `dev-clean` are dropped, the 64 from `train-clean-100` go to train only, since LibriVAD has their speech, and the 224 from `train-clean-360` are split 80/10/10 by speaker; none comes from `test-clean`.

### Speaker identity

- A speaker is identified by dataset, language and speaker ID (owner, 2026-11-18): the same ID speaking another language is a new speaker. This is the definition behind every "speaker-disjoint" above and the key `verify` is to check.
- The one exception: datasets derived from one corpus count as one dataset, so LibriSpeech, LibriVAD, VOiCES and the Picovoice benchmark share their LibriSpeech speaker IDs, and the VOiCES split rules above stay (owner, 2026-11-18).
- In three places the code is stricter than the rule and stays as coded (owner, 2026-11-18): Common Voice and MLS keep a dev or test speaker ID out of train in every language of the dataset, not only in its own; the speaker cap counts a dataset's speaker ID across all its languages; a reserved speaker is reserved in every language of its split.
- Under the rule, MLS Portuguese reader 2961 and MLS Italian reader 8842 are different speakers from the LibriSpeech readers with the same IDs (`test-clean` and `dev-clean`) and are not excluded ([0024](0024-training-data-licence-policy.md)). The same ID in two languages across validation and test is reported as a count, not excluded.

### Tiers

- The tiers are Small, Medium, Large and Big, each a superset of the one below, and Big is the whole pool (owner, 2026-11-27). Large is not defined yet.
- Each has a train, a validation (dev) and a test split (owner, 2026-11-06), and takes its validation and test rows from those of the pool.
- Small ([0028](0028-small-tier.md)) and Medium ([0029](0029-medium-tier.md)) take every language with more than 10 kept hours, with 2 and 10 sample hours of train per language (owner, 2026-11-27). [Nesting](0028-small-tier.md#nesting) says how a row records its tiers and what a rebuild costs, and [0017](0017-experiment-budget.md) what the tiers are used for.

### Storage and pointers

- Everything stored is 16 kHz mono FLAC (owner, 2026-11-06); nothing is stored at 8 kHz. Sources above 16 kHz are converted with ffmpeg, with the version recorded ([0009](0009-native-16khz-and-one-resampler.md)).
- Constructed (augmented) audio lives in tar shards, and the rows of unmodified sources point into `datasets/raw`; the layout is per dataset (owner, 2026-11-10). The [spec](../spec/dataset-construction.md#goals) has these decisions with their dates: one plan per clip, split Parquet files with a tier index read through Polars, and the interim set.

### Acoustic mix

The [spec](../spec/dataset-construction.md#acoustic-mix-augmented-sources) has the shares, the DEMAND scene table, the limits and the cutting into samples.
The decisions:

- Single utterances are padded to about 33% speech (Kretzschmar 2023: best at 33%, overfitting at 50%) (owner, 2026-11-06).
- The conditions are LibriVAD's nine noise categories plus clean and competing talker; music is not used; noise comes from our pools, not LibriVAD's files; SNR is uniform over {−5, 0, 5, 10, 15, 20} dB, LibriVAD's grid; transients are synthetic clicks and DTMF only, with no typing or handling noise (owner, 2026-11-06).
- Babble draws from the same language, from reserved speakers of the sample's own split never used as foreground (owner, 2026-11-04); Japanese and Mandarin do so with p = 0.5 and otherwise draw from any language (owner, 2026-11-03).
- DEMAND is split by scene, never by channel (owner, 2026-11-18), and its stated limits are seen noise in the test audio (owner, 2026-11-18, 2026-11-20; [0020](0020-evaluation-benchmarks.md#noise-in-the-test-audio)).
- MUSAN noise files are sorted into the nine categories by keyword (owner, 2026-11-06); MUSAN contributes noise only, in one pool shared by all splits (owner, 2026-11-03, 2026-11-04).
- Common Voice noise is mixed relative to a baseline estimated with WADA-SNR ([`docs/project/notes/speech-quality.md`](../notes/speech-quality.md)), the only SNR estimate (owner, 2026-12-01).

## Consequences

- Results are reported per dataset (owner, 2026-11-03): no macro averages over languages (owner, 2026-11-03), no per-language results and no per-family headline (owner, 2026-11-04).
  Test-broad is the exception, pooled into one number ([0020](0020-evaluation-benchmarks.md#reporting)) (owner, 2026-12-04).
- Common Voice dominates the pool with 75.2% of the kept hours; nothing caps it per source or language in the pool, while Small and Medium share each language's target over its sources ([0028](0028-small-tier.md), [0029](0029-medium-tier.md)).

## Open questions

- How Large shares its sample hours. The published Small is 114.4 sample h and Medium 574.3, in 46 languages ([0028](0028-small-tier.md), [0029](0029-medium-tier.md)); Big, not yet built, is the whole pool; plan config `ddb76c7e` gives it 31,189.8 sample h in 52 languages (the pool figure above, 31,189.0, takes out the pairs over the bar after planning; see the [notes](../notes/datasets.md#hours-per-source)). The six languages under 10 kept h (Korean, Croatian, Upper Sorbian, Chuvash, Guarani, Kazakh) are in Big only.
- How the CallHome mirror's audio relates to the original two-channel 8 kHz calls, whether TalkBank's CHAT transcripts line up with it closely enough for forced alignment, once TalkBank access exists, and what the dominant-speaker task of [0022](0022-frame-labels.md) means for its overlapping turns, which are used as given.
- Whether LibriVAD's own labels follow the gap rule of [0022](0022-frame-labels.md) (not checked).
- Whether the shares, the WHAM! `tt` use in the test split, the dither padding, the chunking of MLS and SWC and the reserved-speaker share stay as proposed; they are settled at the owner checkpoint of the [dataset construction spec](../spec/dataset-construction.md#proposals-to-check).
- Why Buckeye, ESC-50, LibriMix noise and AudioSet stay out. Their caveats (non-commercial; AudioSet decays as YouTube videos disappear) do not exclude them by licence ([0024](0024-training-data-licence-policy.md)); they are listed as [candidates not fetched](../notes/datasets.md#candidates-not-fetched).
- Why English MLS stays out. LibriSpeech covers read English and MLS English train shares speakers with LibriSpeech train, while LibriSpeech reaches training only through LibriVAD; the fetcher only omits it.

## References

- Kretzschmar 2023
- LibriVAD (SSR; Stylianou et al., Computer Speech & Language 102, article 102043, doi 10.1016/j.csl.2026.102043; the preprint arXiv 2512.17281 is from 2025, the journal issue is dated 2027-02)
- MLS (Pratap et al. 2020, arXiv 2012.03411)
- WHAM! (Wichern et al. 2019, arXiv 1907.01160)
