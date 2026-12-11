# Forced alignment

A comparison of the Montreal Forced Aligner (MFA 3.x with its pretrained models) and the MMS forced aligner in torchaudio (`MMS_FA`) as labelling tools for OpenVAD.
Third-party facts are as checked on 2026-11-04 unless a line gives another date.

The labels we need: word-level speech intervals from forced alignment, turned into 10 ms speech/non-speech frames, where a gap between two words shorter than G = 200 ms (owner, 2026-11-06) counts as speech and a longer one as non-speech ([0022](../adr/0022-frame-labels.md)).
The data: Common Voice 27.0, Multilingual LibriSpeech, VoxPopuli, FLEURS and Speech Commands (train, dev and test) in the languages of 0018: Common Voice's 53 locales give 52, and FLEURS adds Bosnian and Croatian ([language table](datasets.md#language-table)).
Every section before [Recommendation](#recommendation) states sourced facts only; the recommendation records the model choice that [0025](../adr/0025-alignment-labelling.md) rests on and the alternative it did not adopt (`MMS_FA`).
Anything not checked against a primary source is marked "not verified".

## Summary

| Aspect | MFA 3.x | `MMS_FA` (torchaudio) |
| :-- | :-- | :-- |
| Method | Gaussian mixture model with hidden Markov model (Kaldi), phones from a pronunciation dictionary | wav2vec 2.0 CTC model, characters of uroman-romanised text |
| Per language | acoustic model, dictionary, G2P for out-of-vocabulary words | none; text romanised with uroman and normalised to `a` to `z` and `'` |
| Output | word and phone intervals | character spans, grouped into words by the caller |
| Frame step | 10 ms | 20 ms |
| Word onset error, English (MFA 2026 paper) | 19.9 to 25.4 ms mean | 43.1 to 49.5 ms mean |
| Pauses | optional silence phone `sil` between words | CTC blank, shared with "repeat the previous token" |
| Failure signal | beam failure, per-utterance log-likelihood and other metrics in `alignment_analysis.csv` | per-frame probability of the aligned token |
| Hardware | CPU, multiprocessing | CPU or CUDA |
| Code licence | MIT | BSD-2-Clause (torchaudio) |
| Model licence | CC BY 4.0 (`*_mfa`), CC0 (`*_cv`) | CC BY-NC 4.0 |
| Status | v3.4.4, 2026-11-16; 4.0 changes the `align` signature | `forced_align` and `MMS_FA` still in torchaudio 2.11.1 (2026-10-28) |

## Alignment accuracy

All published boundary evaluations found are on English corpora (TIMIT, named after Texas Instruments and Massachusetts Institute of Technology, and Buckeye), except one preprint with German, Dutch and Hebrew.
None is on Common Voice, audiobooks, parliament speech or noisy audio.

### Word boundaries

MFA 2026 paper (McAuliffe et al., Interspeech 2026, Table 4): word onsets, mean absolute error in ms and share of onsets within a tolerance.

| Aligner | TIMIT mean | ≤ 10 ms | ≤ 25 ms | ≤ 50 ms | ≤ 100 ms | Buckeye mean | ≤ 10 ms | ≤ 25 ms | ≤ 50 ms | ≤ 100 ms |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| MFA ARPA 3.0 (`english_us_arpa`) | 19.93 | 44.99% | 66.50% | 91.61% | 98.38% | 21.75 | 48.76% | 70.16% | 91.35% | 97.29% |
| MFA Global 3.0 (`english_mfa`) | 22.33 | 42.33% | 61.98% | 89.53% | 97.73% | 25.35 | 47.27% | 67.77% | 89.30% | 95.51% |
| MFA ARPA 1.0 | 28.18 | 35.07% | 56.95% | 84.03% | 95.76% | 27.22 | 39.30% | 61.99% | 87.91% | 95.65% |
| MMS | 43.06 | 13.05% | 26.52% | 63.73% | 95.91% | 49.54 | 9.58% | 20.27% | 61.85% | 92.05% |

- The paper evaluates word onsets ("beginning timestamps"), not ends.
- Spontaneous-speech utterances were cut at 300 ms silences and padded with 200 ms of silence on either side; utterances of three words or fewer were dropped.
- The paper's scripts run `MMS_FA` with the reference transcript and `with_star=False` (`alignment/word_align_w2v2.py` in `mfa-interspeech2026`); that this script produced the `MMS*` row is my reading of the repository, not stated in the paper.
- The paper concludes that MFA 3.0 "substantially outperforms all three neural ASR-based aligners on both datasets", with the largest gap at 10 and 25 ms.

Rousso et al. 2024 ("Tradition or Innovation", Interspeech 2024): word end timestamps, share within a tolerance.

| Aligner | TIMIT ≤ 10 | ≤ 25 | ≤ 50 | ≤ 100 | Buckeye ≤ 10 | ≤ 25 | ≤ 50 | ≤ 100 |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: |
| MFA (982 h LibriSpeech model, ARPABET) | 41.6% | 72.8% | 89.4% | 97.4% | 39.8% | 69.9% | 84.9% | 91.8% |
| MMS | 18.6% | 43.5% | 75.7% | 94.7% | 25.0% | 52.7% | 75.0% | 87.9% |

- Mean / median word end error, TIMIT: MFA 21.9 / 12.5 ms, MMS 68.5 / 29.3 ms.
- Buckeye: MFA mean 976.5 ms (median 13.6 ms), which the authors attribute to drift on input utterances "as long as several minutes"; with errors over 500 ms removed, MFA 27.8 / 12.9 ms and MMS 41.0 / 22.2 ms.
- F1 within 20 ms: TIMIT MFA 65.7, MMS 35.4; Buckeye (errors over 500 ms removed) MFA 65.4, MMS 46.3.
- Only words that MMS and WhisperX recognised correctly were compared (29,057 of 39,834 TIMIT words for MMS), which suggests MMS ASR output rather than `MMS_FA` on the reference; the paper does not name `MMS_FA` (not verified which was used).
- The MFA model is named only as "trained on 982 hours of LibriSpeech" with an ARPABET lexicon; that it is `english_us_arpa` is not verified.

Huang et al. 2024 ("Less peaky and more accurate CTC forced alignment by label priors", ICASSP 2024 per its arXiv comment; co-authors include the torchaudio and MMS authors), Table 1.

| Aligner | Buckeye WBE | Buckeye WDUR | TIMIT WBE | TIMIT WDUR |
| :-- | --: | --: | --: | --: |
| MMS (torchaudio CTC alignment tutorial) | 53 ms | 181 ms | 37 ms | 242 ms |
| MFA `english_mfa` | 41 ms | 251 ms | 23 ms | 313 ms |
| MFA `english_mfa`, fine-tuned on Buckeye | 36 ms | 250 ms | 22 ms | 314 ms |
| Ground truth | 0 | 241 ms | 0 | 305 ms |

- WBE is the mean of the absolute onset and offset errors per word; WDUR is the mean predicted word duration.
- MMS words come out about 60 ms shorter on average than the reference on both corpora; MFA words about 10 ms longer.
- For a standard CTC model of their own, onset errors exceed offset errors (word: 63 vs 54 ms), which the authors read as CTC tending "to delay token predictions".

mfa-models "English alignment benchmarks" page (MFA 3.1.0), mean word boundary error.

| Aligner | Buckeye | TIMIT |
| :-- | --: | --: |
| MFA ARPA 1.0 | 28.8 ms | 25.2 ms |
| MFA 3.0 (`english_mfa` with US MFA dictionary) | 26.9 ms | 21.0 ms |
| Wav2Vec2 (`MMS_FA`) | 47.6 ms | 37.0 ms |
| WhisperX (`WAV2VEC2_ASR_BASE_960H`) | 58.7 ms | 46.2 ms |
| NeMo Forced Aligner | 95.5 ms | 77.1 ms |

- The page says ARPA 3.0 "shows the best performance across both corpora", but its table has no ARPA 3.0 row (number not verified).
- The page warns against basing decisions on TIMIT: slow, phonetically balanced read sentences, 5 h.

MFA 2017 paper (McAuliffe et al., Interspeech 2017), MFA 1.0 with the LibriSpeech model.

- Buckeye word boundaries: mean 24.1 ms, median 15.8 ms; 33%, 68%, 88% and 97% within 10, 25, 50 and 100 ms.
- The paper compares the 24 ms mean with 26 ms inter-transcriber reliability, and notes 68% within 25 ms against 90% inter-transcriber agreement at 26 ms.
- 2 to 5% of boundaries differ by at least 100 ms.

Weber et al. 2026 (arXiv 2606.10675, preprint; Interspeech 2026 acceptance not verified), word boundary accuracy outside English.

| Corpus | Aligner | ≤ 10 ms | ≤ 25 ms | ≤ 50 ms | ≤ 100 ms |
| :-- | :-- | --: | --: | --: | --: |
| German PHONDAT | MFA | 29.9% | 65.4% | 82.1% | 94.3% |
| German PHONDAT | MMS | 21.8% | 44.3% | 74.9% | 91.8% |
| Dutch IFA | MFA | 4.7% | 7.3% | 11.6% | 19.0% |
| Dutch IFA | MMS | 16.0% | 37.9% | 62.9% | 76.6% |
| Hebrew | MMS (no MFA model) | 14.3% | 41.3% | 76.5% | 94.7% |

- The paper does not say which MFA models and dictionaries it used for German and Dutch, nor why MFA fails on Dutch (not verified).

### Phone boundaries

- MFA 2017: Buckeye phone boundaries mean 17.0 ms, median 11.2 ms; 41%, 77%, 93%, 98% within 10, 25, 50, 100 ms; the 17 ms equals the reported inter-transcriber figure.
- mfa-models benchmarks (MFA v2.0.0rc8, "alignment score", mean phone boundary error): `english_us_arpa` 2.0a 19.9 ms Buckeye, 17.0 ms TIMIT; `english_mfa` 2.0a 19.4 ms Buckeye, 17.6 ms TIMIT.
- MFA 2026 paper: mean phone boundary error drops from 16.4 to 12.1 ms on TIMIT and from 17.6 to 13.9 ms on Buckeye (ARPA, 1.0 to 3.0); Korean 20.7 to 14.8 ms; the abstract reports mean boundary errors below 15 ms on all four datasets (TIMIT, Buckeye, CSJ, Seoul Corpus).
- `MMS_FA` has no phone output (its tokens are romanised characters), so no phone boundary figures exist for it.

## Language coverage and what each needs

### MFA

- Alignment needs an acoustic model and a pronunciation dictionary; words not in the dictionary become `<unk>` (phone `spn`) unless a G2P model generates pronunciations (`--use_g2p` with the Hugging Face models).
- From 3.4, `MontrealCorpusTools/<name>` on Hugging Face bundles acoustic model, dictionaries and G2P models; `mfa align_hf CORPUS HF_MODEL OUTPUT` replaces the separate dictionary argument.
- Hugging Face hosts 20 such models, all `*_mfa`: Bulgarian, Czech, English (`english_mfa`, `english_us_arpa`), French, German, Hausa, Japanese, Korean, Mandarin, Polish, Portuguese, Russian, Spanish, Swahili, Swedish, Thai, Turkish, Ukrainian, Vietnamese.
- Their `acoustic/meta.json` gives MFCC features at a 10 ms frame shift, 25 ms window, 16 kHz; Polish, Swahili and German say version 3.4.3, trained October 2026; `english_mfa` says 3.3.0 (other models not checked).
- MFA 3.0 models train on large open corpora including Common Voice and Multilingual LibriSpeech (for example `polish_mfa`: 154.7 h Common Voice, 107.9 h MLS, 24.5 h GlobalPhone); noisy Common Voice enters only in the last training round (MFA 2026 paper, Table 2).
- MFA 3.0 tokenises languages without spaces: Mandarin (spacy-pkuseg), Japanese (Sudachi), Korean (Mecab-ko), Thai (pythainlp); for Japanese the G2P works on katakana and for Mandarin on pinyin.
- MFA 3.0 offers cross-language remapping (`mfa remap dictionary`) and adaptation (`mfa adapt`); remapping Korean and Japanese onto the Global English model and adapting it came close to the dedicated Korean model (Seoul Corpus mean phone error 21.8 to 15.9 ms).

Models checked per candidate language (`MontrealCorpusTools/mfa-models` releases; these are release versions, while the Hugging Face `meta.json` above gives other version strings):

| Language | Acoustic model | Trained on | Dictionary | G2P |
| :-- | :-- | :-- | :-- | :-- |
| English | `english_mfa` 3.1.0, CC BY 4.0 | Common Voice EN, LibriSpeech, and other corpora, some NC | `english_mfa` 3.1.0, CC BY 4.0 | `english_us_mfa` 3.0.0 |
| German | `german_mfa` 3.0.0, CC BY 4.0 | Common Voice DE (1,296 h), GlobalPhone DE | `german_mfa` 3.0.0, CC BY 4.0 | `german_mfa` 3.0.0, CC BY 4.0 |
| French | `french_mfa` 3.0.0, CC BY 4.0 | Common Voice FR, GlobalPhone FR, African-accented French | `french_mfa` 3.0.0, CC BY 4.0 | `french_mfa` 3.0.0 |
| Spanish | `spanish_mfa` 3.3.0, CC BY 4.0 | Common Voice ES, MLS ES, Google i18n, M-AILABS and others | `spanish_mfa` 3.3.0 (Spain, Latin America) | `spanish_spain_mfa`, `spanish_latin_america_mfa` 3.3.0 |
| Italian | `italian_cv` 2.0.0, CC0 | Common Voice IT (288 h) | `italian_cv` 2.0.0, CC0 | none |
| Dutch | `dutch_cv` 2.0.0, CC0 | Common Voice NL (93 h) | `dutch_cv` 2.0.0, CC0 | none |
| Polish | `polish_mfa` 2.0.0a, CC BY 4.0 | Common Voice PL, MLS PL, M-AILABS, GlobalPhone PL | `polish_mfa` 2.0.0a, CC BY 4.0 | `polish_mfa` 2.0.0a |
| Portuguese | `portuguese_mfa` 2.0.0a, CC BY 4.0 | Common Voice PT, MLS PT, GlobalPhone PT | `portuguese_mfa` 2.0.0a | `portuguese_brazil_mfa`, `portuguese_portugal_mfa` 2.0.0a |
| Japanese | `japanese_mfa` 3.0.0, CC BY 4.0 | Common Voice JA, GlobalPhone JA, JVS, TEDxJP-10K and others | `japanese_mfa` 3.0.0, CC BY 4.0 | `japanese_mfa` 2.0.1a, `japanese_katakana_mfa` 3.0.0 |
| Mandarin | `mandarin_mfa` 3.0.0, CC BY 4.0 | Common Voice zh-CN and zh-TW, AISHELL-3, THCHS-30, AI-DataTang, GlobalPhone | `mandarin_china_mfa` 3.0.0, CC BY 4.0 | `mandarin_china_mfa` 3.0.0 |

- Dutch is built with the VoxCommunis `nl_epi_acoustic16` and its lexicon `nl_epi_lexicon17`, not with `dutch_cv` 2.0.0 of the table (owner, 2026-11-13; [below](#kabyle-and-dutch-with-voxcommunis-owner-2026-11-13)).
- Further languages with a CC BY 4.0 `*_mfa` acoustic model: Russian 3.1.0, Swedish, Turkish, Korean, Vietnamese and Thai 3.0.0.
- Russian is built with `russian_mfa` 2.0.0a for the acoustic model, the dictionary and the G2P, not 3.1.0 (owner, 2026-11-13); all three are CC BY 4.0 on their mfa-models model cards. With 3.1.0 for all three, `mfa align` stops with `PronunciationG2PMismatchError`: the G2P emits `ɕ`, which the 3.1.0 acoustic model lacks (read from the phone sets in their `meta.json`). The phones of the 2.0.0a G2P are a subset of those of its acoustic model.
- Hausa has `hausa_mfa` 3.0.0 and `hausa_cv` 2.0.0; Kazakh has only `kazakh_cv` 2.0.0 (VoxCommunis, CC0; `acoustic/kazakh/cv/v2.0.0`).
- Also in the `acoustic/` tree of mfa-models (`main`, checked 2026-11-04): `bulgarian_mfa` 3.0.0 and `bulgarian_cv`, `czech_mfa` 3.3.0 and `czech_cv`, `ukrainian_mfa` 3.0.0 and `ukrainian_cv`, `croatian_mfa` 2.0.0a, and `serbocroatian/mfa` 3.3.0. Bosnian has no directory of its own; the model that labels it is in [models without a ready MFA release](#models-without-a-ready-mfa-release-owner-2026-11-20).
- The same tree has a legacy `acoustic/arabic.zip`, although Arabic counts as a language without an MFA model; whether it is usable is not verified.
- The model cards list corpora, not splits, so the aligners may have seen Common Voice and MLS dev and test audio.

The `*_cv` models in mfa-models are VoxCommunis models (Ahn and Chodroff 2022), all v2.0.0, "compatible MFA version v2.0.0", trained on Common Voice 7.0, CC0, with a `*_cv` dictionary from Epitran or XPF and no MFA G2P model.
The table lists the 14 whose hours and speakers were read; the same tree on `main` (checked 2026-11-04) holds 32 acoustic models of this kind, also for Armenian, Bulgarian, Chuvash, Czech, Greek, Guarani, Hausa, Kazakh, Kurmanji, Polish, Portuguese, Russian, Upper Sorbian (`upper_cv`), Swedish, Thai, Turkish, Ukrainian and Vietnamese.

| Model | Hours | Speakers | Phone set |
| :-- | --: | --: | :-- |
| `italian_cv` | 288 | 6,125 | Epitran |
| `bashkir_cv` | 247 | 835 | XPF |
| `tamil_cv` | 198 | 521 | XPF |
| `dutch_cv` | 93 | 1,352 | Epitran |
| `basque_cv` | 91 | 842 | XPF |
| `belarusian_cv` | 91 | 3,620 | XPF |
| `uyghur_cv` | 41 | 281 | Epitran |
| `kyrgyz_cv` | 37 | 206 | Epitran |
| `tatar_cv` | 28 | 187 | Epitran |
| `hungarian_cv` | 16 | 116 | XPF |
| `romanian_cv` | 11 | 192 | XPF |
| `georgian_cv` | 6 | 109 | XPF |
| `abkhaz_cv` | 2 | 28 | XPF |
| `uzbek_cv` | 0.24 | 5 | Epitran |

- The model cards say they were trained on read speech in low-noise environments and recommend a wider beam when data diverges.
- MFA 3.4.3 runs `italian_cv` 2.0.0 (made by MFA 2, `meta.yaml` instead of `meta.json`) and the newer VoxCommunis `ca_vxc_acoustic16` (made by MFA 2.2.17) without changes; see [MFA calibration run](#mfa-calibration-run-2026-11-08) for how well.

VoxCommunis itself (`pacscilab/VoxCommunis` on Hugging Face, CC0, updated 2026-07-19) holds newer MFA acoustic models, lexicons and word- and phone-level TextGrids of the validated Common Voice clips, built from Common Voice 16 to 23.

- It has newer models for all 14 `*_cv` languages above (Common Voice 16 or 17; Tatar 20).
- It has models for 10 of the 18 languages surveyed here that have no model in mfa-models: Catalan (CV 16, no lexicon file listed), Welsh (20), Bengali (17), Estonian (20), Finnish (20), Kabyle (20), Kinyarwanda (17), Luganda (20), Cantonese (19; a toned model from 21) and Mongolian (19).
- It has none for Persian, Urdu (only Common Voice 7.0 TextGrids on the older OSF page, and a `urdu_cv` dictionary in mfa-models), Meadow Mari, Arabic, Laz, Kabardian, Adyghe and Puno Quechua.
- Which MFA version trained the newer models is not stated on the dataset card (the OSF page says MFA 2.0 for the original release).

### `MMS_FA`

- One acoustic model for all languages: wav2vec 2.0 (24 layers, 1024 dimensions, about 300M parameters, 1.18 GB download), 28 output tokens (blank, `a` to `z`, `'`) plus the star token.
- The torchaudio docstring says "Trained on 31K hours of data in 1,130 languages"; the multilingual tutorial says 23,000 hours from 1,100+ languages (the two disagree).
- The MMS paper's initial alignment model was trained on FLEURS and Common Voice 8.0 (8K h, 127 languages); the final 31K h model includes that data, so FLEURS was in its training data (which FLEURS splits is not verified).
- The transcript must be normalised by the caller: romanised with uroman, lower-cased, everything but `a` to `z`, `'` and space removed (tutorial code); languages without word boundaries (Chinese, Japanese, Korean) need word segmentation first.
- The tutorial notes that uroman left "1882" as digits, which normalisation then deleted; romanising numbers "is known to be a non-trivial task".
- uroman: Python package `uroman` 1.3.1.1 on PyPI (released 2024-06-27); the Perl version ended at 1.2.8 (2021).
- uroman's Chinese example in the MMS paper gives Mandarin syllables ("nijiaoshenmemingzi"); how it romanises Cantonese text is not verified.
- Star token: `get_model(with_star=True)` (the default) appends one output whose log-probability is 0 in every frame; the MMS paper inserts it at the start of each text and in place of digits so that untranscribed audio maps to it.
- The token is `*` in torchaudio's dictionary; the tutorials call it `<star>`, as does `ctc-forced-aligner`.
- The MMS language coverage table lists MMS ASR support for 15 of those 18 languages; Adyghe, Kabardian and Puno Quechua have language identification only, so the alignment model probably never saw them (not verified).

## Granularity, frame rate and pauses

### MFA

- Output is a TextGrid per file with word and phone tiers per speaker (MFA 2017 paper).
- Features use a 10 ms frame shift, so boundaries sit on a 10 ms grid; `--fine_tune` re-aligns each boundary at 1 ms steps, with an unclear true accuracy bound because features still use 25 ms windows.
- Phones use a variable 3-state topology with a 10 ms minimum duration (MFA docs; Rousso et al. still state 30 ms, which describes a fixed 3-state hidden Markov model).
- Silence: an optional `sil` phone may occur between words and at utterance edges; `silence_probability` (default 0.5 for untrained lexicons) and `initial_silence_probability` set the prior, and pretrained models carry per-pronunciation silence probabilities estimated in training (Kaldi `get_prons`).
- Silence uses 5 hidden Markov model states, other phones 3; from MFA 3.1 silence states are no longer clustered with speech states, a change made because it "led to gross alignment errors with less clean data".
- `--initial_silence_probability 0.0` forces utterances to start without silence; `--boost_silence` scales the silence probability.

### `MMS_FA`

- Frame rate is 20 ms: the convolutional front end strides 5 × 2 × 2 × 2 × 2 × 2 × 2 = 320 samples at 16 kHz (torchaudio source); each frame sees 25 ms of audio.
- `forced_align` returns one token per frame; `merge_tokens` turns them into character spans with an inclusive start and exclusive end on the 20 ms axis.
- There is no word-boundary token; the caller groups character spans by word, and a word runs from its first character's start to its last character's end.
- There is no silence token: blank covers both "repeat" and silence, and the tutorial notes that blanks next to a word are attributed inconsistently ("Inconsistent treatment of blank token").
- The tutorial cites the "peaky" behaviour of CTC (Zeyer et al. 2021): outputs spike for a label but do not last its duration; pretrained wav2vec 2.0 models tend to spike at the start of a label (paraphrased; the tutorial misspells "occurrences").
- Measured consequence on English: MMS word durations are about 60 ms shorter than the reference (Huang et al. 2024, table above).
- `forced_align` requires the number of frames to be at least the number of tokens plus the number of repeated tokens.

## Robustness and failure signals

### MFA

- Beam 10, retry beam 40 by default; an utterance that fails both is not aligned; the default beam is kept low "so that the fMLLR feature space transform for speaker adaptation is using quality alignments".
- Two alignment passes: speaker-independent, then speaker-adapted (fMLLR); speaker grouping therefore affects results, and `--uses_speaker_adaptation false` skips the second pass.
- MFA writes `alignment_analysis.csv` per utterance: alignment log-likelihood, speech log-likelihood (silence excluded), phone duration deviation (max absolute z-score of log duration), max running short intervals (runs of 10 ms intervals, a sign of text squeezed into too little audio), intensity deviation and SNR (3.4.0 added the last two and the short-interval column).
- The docs warn the log-likelihood is relative to other paths for the same utterance and shifts with speaker adaptation, dialect and noise.
- Out-of-vocabulary words are listed in `oovs_found.txt` and `utterance_oovs.txt`; the out-of-vocabulary phone `spn` can absorb "any amount of vocal noise or speech" (MFA 2017).
- MFA 3.4.3 export desync (seen in Portuguese Common Voice, batch 00006):
  - Cause: MFA's default TextGrid cleanup drops the silence-typed phones and silence words, and `portuguese_mfa` 2.0.0a types `spn` as silence (seen in its TextGrids), where the MFA 3 models type it as out of vocabulary (the real German TextGrid in the test fixtures keeps its `spn` phone under the cleanup). A clip whose words are all out of vocabulary aligns to `spn` alone, so its TextGrid gets a word interval and no phone interval. `textgrid.py` pairs the phone and word intervals of the files of a run by sequence, so every later file then takes the words of its neighbour; the export ends either at a kalpy assertion (`begin < end`, exit 1) or silently with fewer TextGrids than files (exit 0), and the TextGrids written before that can carry the wrong words; in reruns with `-j 1` 20 files of one speaker gave exit 0 and 19 TextGrids, and 23 files of three speakers gave exit 1 and 5 TextGrids, so the symptom does not follow the number of speakers.
  - Affected models: by MFA's code (`dictionary/multispeaker.py`, `calculate_phone_mapping`, lines 1104 to 1111) the same holds only for a model without a `phone_mapping` in its `meta.json` whose phones are position dependent: its phone is `spn_B`, `spn_S` and so on, which is not `self.oov_phone`, so it is typed silence. That can hold for the MFA 2 models of mfa-models (`polish_mfa`, `russian_mfa` 2.0.0a, `swahili_mfa`, `italian_cv` and `kazakh_cv`; `meta.json` does not say whether a model is position dependent). Of these, `russian_mfa` and `swahili_mfa` were measured as affected (calibration check below); the `polish_mfa` sample had 0 clips with an unknown word, so it shows no effect either way; `italian_cv` and `kazakh_cv` were not measured. The VoxCommunis models `be_xpf_acoustic17`, `ca_vxc_acoustic16`, `kab_vxc_acoustic20`, `nl_epi_acoustic16` and `rw_epi_acoustic17` are not affected (checked in review).
  - Fix: `align` therefore runs `mfa align --no_textgrid_cleanup` and has `read_alignment` skip the silence by name, with a set for each tier (`sil` in the phones tier and `<eps>` in the words tier, besides the empty label; every downloaded acoustic model names them so, and a word `sil` stays speech, as the French, Turkish and Polish dictionaries have one: one set for both tiers would drop it) and join clitic parts less than 20 ms apart (`l'` and `homme`), the one other thing the cleanup did to the words tier; and `_align_round` fails the run when a clip has an analysis log-likelihood and no TextGrid, which only an early end of the export leaves.
  - Effect on the output: compared with the cleanup, speech labels are the same (the word intervals and every metric of clips without an unknown word were identical in both modes on the same corpus for Portuguese and French), and so do the log-likelihoods, since MFA writes `alignment_analysis.csv` before the export. The phone metrics change for the affected models: `spn` counts as a phone, so a clip with an out-of-vocabulary word has a larger `n_phones`, `oov_words` and `rate`, and its `spn` can exceed the 500 ms phone length, as it can with the MFA 3 models.
  - Finished batches: **a batch aligned with the cleanup keeps its phones tier** (no `spn` phone for an affected model) and its frozen calibration thresholds are fitted on it; the fix touches neither `state.json` nor the batch digests, so such a batch is not redone by it. Finished batches of the affected languages keep the old rule (owner, 2026-11-15), so no `phone_too_long` comes from an `spn` there; the only re-alignment is of the batches the desync scan flags (a `no_alignment` drop whose transcript is all out of vocabulary), which are deleted and aligned again. Batches aligned without the word `sil` fix have dropped a word `sil` from their speech and are not redone either.
  - Frozen calibrations (`rules.json`), checked for four pairs of the full build (`openvad-v1`) only: those of common-voice/pt, common-voice/pl, fleurs/ru and fleurs/sw match a rerun with the fixed code and are not desynced (the calibration digests match; the missing clips are blank analysis rows, none all out of vocabulary, and no export is truncated). Floor and rate shifts are at most 0.26, the same as in a rerun of the old mode as a control (MFA run noise). `spn` as a phone raises `phone_too_long` in ru (5 to 42 of about 808 clips) and sw (65 to 85); pt and pl are unchanged (the pl sample has 0 clips with an unknown word). The check replaces no `rules.json`. The other frozen calibrations are not checked and may come from a run that desynced.
  - Switch batch per language, full build (configuration `full`, work directory `openvad-v1`): the first batch aligned with `--no_textgrid_cleanup` is
    - `common-voice/th`: 00002
    - `common-voice/pt`: 00006
    - `common-voice/be`: 00072
    - `mls/de`: 00007
    - `voxpopuli/en`: 00069
    - Old-mode are the earlier batches of the five languages above and everything of Common Voice ha, ko, sv, vi, nl, tr, pl and kab, Speech Commands en, FLEURS except kk, and VoxPopuli de. Everything else uses the fixed code from batch 00000.
- MFA 3.4.3 and 3.4.4 (`g2p/generator.py`, lines 629 and 695) crash `mfa align` with `ValueError: min() iterable argument is empty` when the first G2P result is empty, which some out-of-vocabulary forms give (Thai `น์`, lone `แ`; possible in French, Russian, Korean and Japanese too); the first result is a random pick (the word list is a Python `set`), about 3% of Thai batches on average (5% for batch 00019). `_mfa` reruns the same call on exactly that signature, 3 runs in all, the reruns without `PYTHONHASHSEED` (the lanes pin it to 0, which would fix the set order) (owner, 2026-11-17); the form becomes an `spn` word as in a lucky run, so no drop reason and no schema change. Known hole: a round whose only G2P-able out-of-vocabulary forms all have empty results fails all three runs.
- MFA 3.4.4 NFKC-folds every `.lab`, so a full-width `））` reaches the Japanese tokeniser as `))`; the tokeniser keeps a lone `)` as a word with no reading, the pronunciation list ends one token shorter than `normalized_text` and `normalize_text` raises an `IndexError` at the next out-of-vocabulary word. `prepare_transcript` collapses a run of closing brackets to its first character for `ja` only. With the collapse, a scan of 278k prepared ja transcripts found no other token-count mismatch except one clip whose reading keeps a space (more tokens, no crash); other bracket shapes (`()`, `)、)`) can still desync the tokeniser.
- MFA's Japanese tokeniser turns each space of a transcript into `_` (reading キゴウ), which glues the neighbouring words; this holds for every ja batch.
- MFA 2026: small transcript or dictionary errors "often only has local effects", but "even small deviations can sometimes lead to catastrophic misalignments".
- The troubleshooting page says MFA "is not intended to align single files, particularly if they are long, have noise in the background"; `mfa segment` can cut long files with energy-based or SpeechBrain VAD.
- MFA docs read here describe no number or abbreviation expansion (not verified that none exists).
- LibriSpeech precedent: 46 utterances of the 960 h could not be aligned (CorentinJ alignments); Lugosch reports "a small number" of failures.

### `MMS_FA`

- The star token handles missing text at the start (or wherever it is inserted); the MMS paper also replaced digits with it.
- `forced_align` returns a per-frame log-probability of the aligned token; the tutorials use the span-length-weighted mean probability per word as a score.
- The MMS paper filtered alignments with the length-normalised difference between the forced path and the greedy path, `(log P(Y_aligned|X) − log P(Y_greedy|X)) / T`, keeping scores above −0.2; torchaudio does not compute this score (the greedy path has to be decoded separately).
- The MMS paper chunked long recordings into 15 s pieces for the acoustic model and concatenated the emissions; its GPU Viterbi needs O(L) GPU memory and handles very long audio.
- `forced_align` only supports batch size 1.
- Neither tool reports words that are in the text but not spoken as such; for MFA the short-interval and duration metrics hint at them, for CTC a low token score does (my reading, not verified in either set of docs).

## Speed and hardware

- MFA runs on CPU only; Huang et al. 2024: "MFA does not support GPU".
- MFA uses multiprocessing; `-j/--num_jobs` defaults to 3.
- MFA 2017: the 1,000 h LibriSpeech corpus aligned in 80 h on 12 3.4 GHz processors.
- Huang et al. 2024: MFA aligned the 20 h Buckeye corpus in 9.5 min with 8 CPU jobs.
- McAuliffe's 2021 blog: MFA 2.0 aligned 16.5 h of Buckeye "under 15 minutes" on 12 cores.
- MFA installs from conda-forge (Kaldi, OpenFst, Pynini); a `Montreal-Forced-Aligner` 3.4.3 and a `kalpy-kaldi` package exist on PyPI, but a pip-only install does not work: `kalpy-kaldi` needs a Pynini built with conda-forge's API patch (`tools/README.md`).
- `forced_align` has CPU and CUDA implementations; the MMS paper's Figure 4 shows the GPU version scaling to 2,000 s inputs where CPU alternatives slow down (no throughput number given).
- `MMS_FA` CPU throughput is not documented (not verified).

## Licences

| Component | Licence | Source |
| :-- | :-- | :-- |
| MFA code | MIT | GitHub repository |
| `*_mfa` acoustic models, dictionaries, G2P (incl. `english_us_arpa`) | CC BY 4.0 | mfa-models `LICENSE`, model cards, Hugging Face cards |
| `*_cv` models and dictionaries | CC0 | mfa-models model cards |
| VoxCommunis (models, lexicons, TextGrids) | CC0 | Hugging Face dataset card |
| Epitran | MIT | GitHub |
| XPF | not verified | GitHub shows no licence |
| torchaudio code | BSD-2-Clause | GitHub |
| `MMS_FA` weights | CC BY-NC 4.0 | torchaudio docstring; fairseq MMS README: "The MMS code and model weights are released under the CC-BY-NC 4.0 license" |
| fairseq repository | MIT | GitHub (the MMS subfolder states CC BY-NC 4.0) |
| uroman | MIT-style permission notice plus a clause that "Any publication of projects using uroman shall acknowledge its use" with a fixed sentence | `LICENSE.txt` |
| `ctc-forced-aligner` code | BSD-2-Clause in `LICENSE`, but `pyproject.toml` declares "CC-BY-NC 4.0" | GitHub |
| `MahmoudAshraf/mms-300m-1130-forced-aligner` | CC BY-NC 4.0 | Hugging Face card |

- Epitran 1.35.3 (PyPI, checked 2026-11-08) is MIT, and its dependencies as locked are permissively licensed: panphon (MIT), regex (Apache-2.0 and CNRI-Python), marisa-trie (MIT; the bundled C++ library is BSD-2-Clause or LGPL-2.1-or-later, used here under BSD-2-Clause), requests (Apache-2.0), jamo (Apache-2.0), unicodecsv (BSD), PyYAML (MIT), editdistance (MIT), munkres (Apache-2.0), pandas (BSD-3-Clause), certifi (MPL-2.0), charset-normalizer (MIT), urllib3 (MIT) and idna (BSD-3-Clause). None is GPL or unlicensed. Epitran is the root dependency group `align`, outside the default groups: `uv sync --all-packages --group align`.
- No GNU General Public License component appears in either chain (MFA, Kaldi, torchaudio, uroman). Checked on 2026-11-07 in each repository: MFA is MIT, Kaldi Apache-2.0, kalpy and `kalpy-kaldi` MIT, Pynini and OpenFst Apache-2.0 (see `tools/README.md`). The XPF licence was not checked (not verified).
- Whether labels produced with CC BY-NC weights carry any obligation is a legal question the licence text does not settle; not verified.

## Recommendation

This section is the recommendation, not a sourced fact; [0025](../adr/0025-alignment-labelling.md) follows its MFA part.
[0025](../adr/0025-alignment-labelling.md) labels with MFA: pretrained models (`*_mfa`, `*_cv`, VoxCommunis and, for Cantonese, the HKCantonese `acoustic_model_cv19_v3`) and, for Catalan only, the self-trained `ca_openvad`, and [0018](../adr/0018-datasets.md#languages) leaves out the 8 languages that have none: Persian, Urdu, Meadow Mari, Arabic, Laz, Kabardian, Adyghe and Puno Quechua.
Which languages and pairs the build leaves out is in [0018](../adr/0018-datasets.md#speech-sources).
`MMS_FA` is a researched alternative that was not adopted; the parts below that concern it apply only if it is picked up later.

### Which aligner for which language

- MFA: it has the best measured word boundaries of any tool in every English comparison, a 10 ms grid that matches ours, and per-utterance failure metrics that the drop rules of [0025](../adr/0025-alignment-labelling.md) already use. The model of each language is a row of `training/src/openvad_train/dataset/mfa_models.tsv`.
- 23 rows use an official `*_mfa` acoustic model with a G2P model of its release for out-of-vocabulary words (`--g2p_model_path`): English, German, French, Spanish, Polish, Portuguese, Japanese, mainland and Taiwan Mandarin, Russian, Swedish, Turkish, Korean, Vietnamese, Thai, Hausa, Swahili, Czech, Bulgarian, Ukrainian, Croatian, Bosnian and Serbian.
- Kazakh uses `kazakh_cv` with its dictionary. No other `*_cv` model of mfa-models (Common Voice 7.0) is used: VoxCommunis has newer models (Common Voice 16 to 20), and some `*_cv` models are trained on very little audio (`uzbek_cv` 0.24 h and 5 speakers, `abkhaz_cv` 2 h, `georgian_cv` 6 h).
- Catalan uses `ca_openvad` ([below](#catalan-self-trained-model-owner-2026-11-20)), and Cantonese uses the HKCantonese `acoustic_model_cv19_v3` with `cv19_val_lexicon_v3`.
- The other 28 rows are VoxCommunis models. A word their lexicon lacks gets a pronunciation in the lexicon's phone set by one of these routes:
  - Epitran extends the lexicon of Italian (`ita-Latn`, owner, 2026-11-20), Dutch (`nld-Latn`, owner, 2026-11-13), Bengali, Kyrgyz, Uzbek, Mongolian and Tamil, and builds the whole lexicon of Kinyarwanda.
  - For 18 languages, a G2P model that OpenVAD trained on the lexicon (`<language>_openvad`, [models without a ready MFA release](#models-without-a-ready-mfa-release-owner-2026-11-20)).
  - Belarusian and Kabyle have no route.
- Belarusian, Kabyle, Kazakh and Cantonese have neither a G2P model nor Epitran, so a word their lexicon lacks stays `spn`.
- Kinyarwanda (`rw_epi_acoustic17`, with a rule-based lexicon from Epitran `kin-Latn`) and Belarusian (`be_xpf_acoustic17`, with its shipped lexicon `be_xpf_lexicon17`) are judged by the quality bar like every language (owner, 2026-11-10). Both are `external` rows of `mfa_models.tsv`: the VoxCommunis files live on Hugging Face, not in mfa-models, so no script fetches them. They are placed by hand at `$OPENVAD_DATA_DIR/models/mfa/<kind>/<name>/<release>/<file>`, where the release is the dataset revision `54d61df1ca273798563e1a48ef9d781ad2a04bc9`. The row has the URLs, sizes and checksums: Kinyarwanda's acoustic zip is 91,993,299 bytes with SHA-256 `1cedc1ec1a589209c4121eb2ff6d85187cd39352fbb0f86fb88956827cdab0a5`; Belarusian's is 91,785,944 bytes with SHA-256 `bb3ed63a88782416a3ee0c43bf402c2cb8bf603998ec03dfa9fd76440b391651`, and its lexicon is 6,137,020 bytes (git blob `2b0b4ed9a025b5a3285d5bf3cc1d1826a04343b4`; Hugging Face publishes no SHA-256 for a file stored in git, so each run's words manifest records it). Before it aligns any language, `align` checks every external model of the run and names all that are missing.
- A language with an acoustic model and no lexicon file gets a rule-based lexicon from Epitran (`dataset/lexicon.py`, `build_lexicon`). `build_lexicon` takes the phone inventory in the model's `meta.json` and leaves out, and counts, every word with a phone outside it. No phone mapping is applied. The inventory is checked per model, because the VoxCommunis models were trained on lexicons with their own segmentation.
- Catalan does not use the VoxCommunis `ca_vxc_acoustic16`, which was trained on a custom lexicon (`ca_lexicon-IPA`) and did not calibrate in the [MFA calibration run](#mfa-calibration-run-2026-11-08). Of 293 common words written by hand (not a corpus), only 135 (46%) have every Epitran `cat-Latn` phone in its inventory, an upper bound because stress marks and vowel reduction were not checked. On 5,000 Common Voice sentences (11,549 word types) 35% of the types and 47% of the tokens fit, with `ɛ` alone missing from 9,059 of the words left out.
- The remaining 8 (Persian, Urdu, Meadow Mari, Arabic, Laz, Kabardian, Adyghe, Puno Quechua) and the FLEURS languages without an MFA model are left out (0018). `MMS_FA` would cover them, with the costs below.
- Re-align Common Voice 27.0 ourselves rather than reuse the VoxCommunis TextGrids, so that every clip has the same model version and logged metrics; use the shipped TextGrids as a cross-check where clips overlap.

### `MMS_FA` as the alternative (not adopted)

- `MMS_FA` everywhere would remove the aligner as a per-language confound in RQ1, but its word onsets are about twice as far off (43 to 50 ms mean against 20 to 25 ms) and its words about 60 ms too short in English.
- For VAD labels, the 200 ms gap rule hides most of that bias inside utterances; it remains at the first onset and last offset of each speech run, which is where a voicebot's latency and end-of-turn behaviour live.
- If the 8 languages are ever added: MFA where it exists, `MMS_FA` only where it must, and measure the difference instead of avoiding it.
- Run both aligners on a few languages that have an MFA model (English, German and one VoxCommunis language) to measure the MMS bias in onset and offset directly; if the bias is stable, a fixed per-aligner correction (for example widening MMS word spans) can be estimated on the Praat set and applied to all `MMS_FA` languages.
- Record the aligner, model and version per clip in the manifest, and report RQ1 results split by aligner.

### Text normalisation

- MFA: its tokenisers handle Japanese, Mandarin, Korean and Thai (sudachipy, spacy-pkuseg, python-mecab-ko and pythainlp in `tools/mfa`); a clip with a digit never reaches it (numerals, below).
- `MMS_FA`: insert the star token at the start and end of each transcript and in place of digits, as the MMS paper did, since Common Voice and VoxPopuli clips can have speech or noise outside the text.
- With `MMS_FA`, Cantonese would need a word segmenter and a check that uroman's output is usable; if VoxCommunis covers it, MFA avoids the question.
- MFA, numerals (owner, 2026-11-13): a clip whose transcript has a digit (any `str.isdigit` character: every Unicode decimal digit, so Thai, Arabic-Indic and full-width ones, and superscript, subscript and circled digits; not fractions, Roman numeral characters or CJK numeral ideographs) is not sent to MFA and is dropped as `numeral`. MFA turns each digit word into `<unk>` and labels it one `spn` phone lasting the whole spoken number, so the fixed 500 ms phone rule dropped 67 to 90% of such clips. The labels would be guesses. A clip already in a finished table stays there. Like `no_transcript` and `decode_failed`, the reason is before MFA, so the quality bar leaves these clips out of both its rates. The skip is inside each round, so it changes neither the batches nor `state.json`. The calibration run records `sent` (the clips MFA got) and `numeral` beside `clips`, and the bar's figures for a language that did not calibrate use `sent`.

### Validation

- The hand check, and the deferred 500-clip check, are in [0025](../adr/0025-alignment-labelling.md#quality-bar-and-hand-check).
- Report signed onset and offset errors, not only absolute ones: the expected CTC failure is a bias (late onsets, early offsets), which a shift or padding can correct, while MFA errors are expected to be symmetric.
- If `MMS_FA` is used: map its spans to 10 ms by splitting each 20 ms frame into two, and state that its labels have 20 ms resolution.
- If `MMS_FA` is used: define its drop rules before the run: the MMS paper's greedy-path score above −0.2 as a starting point, plus the duration and coverage rules of [0025](../adr/0025-alignment-labelling.md) that do not depend on MFA metrics.

### Licence and tooling

- `MMS_FA` weights are CC BY-NC 4.0; [0024](../adr/0024-training-data-licence-policy.md) accepts labelling tools under an NC licence (they are not shipped), but `MMS_FA` is not used.
- The thesis must carry uroman's acknowledgement sentence if `MMS_FA` is used.
- MFA is built from source (owner, 2026-11-06): `tools/montreal-forced-aligner` pinned to v3.4.4 and `tools/kaldi` as git submodules, `just build-mfa` compiling Kaldi into `tools/kaldi/dist` and setting up the uv project `tools/mfa` (editable MFA, `kalpy-kaldi`, a patched `pynini`), run with `just mfa`; conda-forge `kaldi` as `KALDI_ROOT` is the fallback ([0025](../adr/0025-alignment-labelling.md)). The exact versions and the reasons for the build steps are in `tools/README.md`.

## MFA calibration run (2026-11-08)

A measurement on Common Voice only, run on the M3 Pro Mac reading the share over SMB (owner, 2026-11-08), not on the workstation.
Each language took 200 clips in rank order, at most 10 per speaker, the calibration batch's selection, so the calibration batch and the one label batch hold the same 200 clips.
All numbers below are from these runs.

### Coverage

The calibration set is every Common Voice locale extracted on the share (`.<locale>-extracted`, 34 of 53 at the run) with over 200 validated hours (`clip_durations.tsv` over `validated.tsv`, no decode) whose row is a `*_cv` or VoxCommunis model or had no model chosen, plus English, German, Japanese and Mandarin.

| Locale | Validated h | In the calibration run as |
| :-- | --: | :-- |
| `ca` | 3,465.7 | MFA run, `ca_vxc_acoustic16` by override |
| `en` | 2,723.8 | MFA run |
| `rw` | 2,034.0 | feasibility row |
| `be` | 1,808.7 | feasibility row |
| `de` | 1,385.7 | MFA run |
| `kab` | 568.0 | feasibility row |
| `eu` | 482.6 | feasibility row |
| `ug` | 460.5 | feasibility row |
| `lg` | 435.6 | feasibility row |
| `ja` | 386.7 | MFA run |
| `it` | 357.8 | MFA run |
| `ba` | 257.8 | feasibility row |
| `zh-CN` | 254.1 | MFA run |
| `ka` | 251.0 | feasibility row |
| `ta` | 234.5 | feasibility row |
| `ab` | 204.9 | feasibility row |
| `yue` and `zh-HK` | 313.1 (204.1 and 109.0) | feasibility row |

- Over 200 h with a `*_mfa` row, so not in the calibration run: `es` (619.9 h), `fr` (1,095.3 h), `sw` (407.5 h), `ru` (254.4 h).
- The index maps `zh-HK` to Cantonese (`yue`), as it maps `zh-CN` to Mandarin, so the two Cantonese locales count together.
- `ka`, `ta` and `ab` are over 200 h validated but under 200 h in the train pool (193.2, 182.1 and 157.4 h, [datasets](datasets.md)); under a pool reading they would leave the set. Cantonese would not: its train pool is 264.5 h (182.3 h `yue` and 82.2 h `zh-HK`).
- Missing: none of the languages of the calibration run. The 19 locales not extracted at the run (`cs`, `et`, `mn`, `sv-SE`, `ky`, `bn`, `tt`, `cv`, `hy-AM`, `ro`, `el`, `fi`, `bg`, `sr`, `gn`, `hsb`, `vi`, `ha`, `ko`) have under 200 validated hours in their extracted TSVs ([datasets](datasets.md)); the largest is `cs` with 77.3 h (the release statistics, an estimate of validated clips times the mean duration, gave 81.6 h).

### Per-language table

Failure rate is `no_alignment` (MFA wrote no TextGrid or a blank analysis row) over the clips sent to MFA; no clip was dropped before MFA for a missing transcript or a failed decode. Drop shares are of the aligned clips. The fixed rules are the wider beam, word and phone length, coverage and the first 20 ms; the fitted rules are the speaking rate and the log-likelihood floor, which with 200 clips are fitted on the same clips they judge, so the floor removes about 5% by construction.

| Language | Model | Clips | Failure rate | Fixed-rule drops | Fitted-rule drops | Kept | Calibration (clips, speakers, aligned, passing fixed rules) |
| :-- | :-- | --: | --: | :-- | :-- | --: | :-- |
| `de` | `german_mfa` 3.0.0 | 200 | 1 (0.5%) | 9 (4.5%): beam 1, word 2, phone 5, coverage 1 | 12 (6.0%): rate 2, log-likelihood 10 | 178 | 200, 160, 199, 190 |
| `en` | `english_mfa` 3.1.0 | 200 | 5 (2.5%) | 36 (18.5%): beam 13, word 8, phone 13, coverage 1, onset 1 | 8 (4.1%): log-likelihood 8 | 151 | 200, 189, 195, 159 |
| `it` | `italian_cv` 2.0.0 | 200 | 1 (0.5%) | 133 (66.8%): beam 1, word 58, phone 65, onset 9 | 6 (3.0%): rate 2, log-likelihood 4 | 60 | 200, 136, 199, 66 |
| `ja` | `japanese_mfa` 3.0.0 | 200 | 2 (1.0%) | 12 (6.1%): beam 4, word 2, phone 3, coverage 3 | 11 (5.6%): rate 1, log-likelihood 10 | 175 | 200, 163, 198, 186 |
| `zh` | `mandarin_mfa` 3.0.0 | 200 | 4 (2.0%) | 36 (18.4%): beam 3, word 3, phone 23, coverage 7 | 18 (9.2%): rate 10, log-likelihood 8 | 142 | 200, 173, 196, 160 |
| `ca` | `ca_vxc_acoustic16`, Epitran lexicon | 200 | 0 in calibration | 168 (84%) in calibration: beam 9, word 4, phone 155 | not fitted | 0 | 200, 143, 200, 32: `too_few_to_calibrate` |

- Japanese and Mandarin aligned with MFA's tokenisers (sudachipy and spacy-pkuseg in `tools/mfa`): a median of 8 words per kept Mandarin clip and an out-of-vocabulary share of 0.4%. Without them MFA 3.4.3 stops with an `ImportError`, it does not fall back. `sudachipy` 0.7 breaks the Japanese tokeniser (`tools/README.md`).
- Korean, Thai and Russian were not in the calibration run. Each went through `mfa align` with 6 real clips per source and language: Korean, FLEURS with `korean_mfa` 3.0.0; Thai, FLEURS with `thai_mfa` 3.0.0; Russian, Common Voice and FLEURS with `russian_mfa` 2.0.0a. Every clip got a TextGrid. Thai had no warning and one `spn` (a Latin word); Russian had no `PronunciationG2PMismatchError`. MFA 3.4.3 raises an `ImportError` without `python-mecab-ko` (Korean) or `pythainlp` (Thai). These runs measured nothing beyond "it aligns": no drop rates, no quality bar.
- Italian fails on length: in the dropped clips the longest phone other than `spn` has a median of 854 ms, so it is not out-of-vocabulary words (their share is 0) but phones of `italian_cv` stretching over pauses. Italian is labelled with the newer VoxCommunis `it_vxc_acoustic17` and its lexicon instead ([models without a ready MFA release](#models-without-a-ready-mfa-release-owner-2026-11-20)).
- Catalan: the lexicon built from the 200 clips held 363 of 975 word types; 612 were left out, most because Epitran gives them a phone outside the model's inventory (`ɛ` above all), 90 only because Epitran passed a hyphen or apostrophe through as a phone. The calibration run aligned with that lexicon. With the punctuation dropped (as `build_lexicon` does; computed without a new MFA run) the same clips give 401 of 975 types (574 left out) and 47.9% of the 1,960 tokens instead of 45.4%. With the 363-word lexicon the left-out words went to `spn`, 155 clips had a phone over 500 ms, and 32 clips passed the fixed rules, under the 50 the calibration needs; the 38 more words would not lift that over 50, but it is not measured.

Throughput, M3 Pro over SMB (MFA's default `--num_jobs 3`, one process decoding):

| Language | Audio per run | MFA s, calibration and batch | Whole round s (with decode) |
| :-- | --: | :-- | :-- |
| `de` | 1,074 s | 54, 53 | 135, 81 |
| `en` | 992 s | 51, 52 | 138, 106 |
| `it` | 1,065 s | 94, 115 | 148, 245 |
| `ja` | 948 s | 107, 102 | 135, 144 |
| `zh` | 970 s | 54, 49 | 94, 81 |
| `ca` | 1,068 s | 25 (calibration only) | 82 |

- A run of 200 clips is dominated by MFA's start. German runs of 20 clips (112.5 s of audio) and 600 clips (3,150 s) took 41.0 and 62.8 s of MFA, so a run costs about 40 s plus about 26 s per hour of audio.
- Decoding the MP3s from the share took 145 s for the 600 clips (0.24 s per clip, about 166 s per audio hour) and 0.4 s per clip on a first read; it, not MFA, bounds a run on this machine.
- Per 1,000 audio hours at German speed, with `align`'s 5 h batches (200 runs): about 2.2 h of fixed cost plus 7.2 h of alignment, so about 9.4 h of MFA, and about 46 h of decoding over SMB in one process. Italian and Japanese took about twice as long per 200-clip run; how that splits into fixed and per-hour cost was not measured. Neither is a workstation figure.
- The first Japanese calibration run took 22 min, mostly before alignment started, while another job read Common Voice transcripts. A rerun took 107 s.

### Feasibility of the other languages

A coverage measurement without any MFA run; the chosen models are in [models without a ready MFA release](#models-without-a-ready-mfa-release-owner-2026-11-20). Every one of them has a VoxCommunis acoustic model and lexicon (`pacscilab/VoxCommunis` on Hugging Face, revision `54d61df1ca273798563e1a48ef9d781ad2a04bc9`); none has an MFA G2P model.

How it was measured, so it can be repeated: the sample is 5,000 sentences of the locale's `validated.tsv`, every k-th row with k = rows // 5,000, through `prepare_transcript` and lower-cased (8,386 to 18,817 word types per language). G2P coverage is the share of those word types (and tokens) that `lexicon.build_lexicon(words, language, model_phones(<VoxCommunis acoustic zip>), transliterate=<g2p>)` keeps, after it drops punctuation: `<g2p>` is `epitran.Epitran(<code>).trans_list` (Epitran 1.35.3) or `xpfcorpus.Transcriber(<code>).transcribe` (xpfcorpus 0.1.1, MIT, the Python interface of the XPF Corpus; run outside the project). Lexicon coverage is the share of the words found, lower-cased, in the VoxCommunis lexicon. The scripts were not committed: they would need a test against Common Voice text.

| Language | VoxCommunis model | `*_cv` in mfa-models | Epitran or XPF code | G2P coverage, types (tokens) | VoxCommunis lexicon coverage, types (tokens) |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `rw` | `rw_epi_acoustic17` | none | Epitran `kin-Latn` | 99.8% (99.9%) | 93% (97%) |
| `be` | `be_xpf_acoustic17` | `belarusian_cv` | XPF `be` | 93% (96%): the model lacks a separate length mark `ː` | 99% (100%) |
| `kab` | `kab_vxc_acoustic20` | none | Epitran `kab-Latn` | 7% (12%): the model lacks a bare `a`, `i`, `u` | 67% (84%) |
| `eu` | `eu_xpf_acoustic17` | `basque_cv` | XPF `eu` | 100% (100%) | 93% (98%) |
| `ug` | `ug_xpf_acoustic17` | `uyghur_cv` | Epitran `uig-Arab` | 19% (27%): the model lacks `a`, `ɛ` | 78% (91%) |
| `lg` | `lg_vxc_acoustic20` | none | Epitran `lug-Latn` | 38% (49%): `ɡ`, `ɾ`, prenasals | 95% (98%) |
| `ba` | `ba_xpf_acoustic16` | `bashkir_cv` | XPF `ba` | 80% (85%): the model lacks `ð`, `θ` | 78% (84%) |
| `ka` | `ka_xpf_acoustic16` | `georgian_cv` | Epitran `kat-Geor` | 34% (39%): `r`, `χ`, affricates | 93% (96%) |
| `ta` | `ta_epi_acoustic17` | `tamil_cv` | Epitran `tam-Taml` | 99.5% (99.7%) | 99% (100%) |
| `ab` | `ab_xpf_acoustic16` | `abkhaz_cv` | XPF `ab` | 48% (56%): `p`, labialised consonants | 28% (43%) |
| `yue` | `yue_epi_acoustic19` (and a toned `yue_vxc_acoustic21_toned`) | none | none for Han script | no word-level G2P for Han script; coverage not measurable | not measured: the text has no spaces and needs a segmenter |

- Where the codes were found: Epitran's codes are the map files of the installed package (`epitran/data/map/<code>.csv`), which has none for Belarusian, Basque, Bashkir or Abkhaz. XPF's are the rule files of the XPF Corpus (`CohenPr-XPF/XPF`, commit `bcc13228ab6a114a9917df25d2b844bd920ce28b`: `Data/be_Belarusan/be.rules`, `Data/eu_Basque/eu.rules`, `Data/ba_Bashkir/ba.rules`, `Data/ab_Abkhaz/ab.rules`), the same codes `xpfcorpus` 0.1.1 takes. XPF's Uyghur is Cyrillic only, while Common Voice writes Uyghur in Arabic script, so `ug` stays on Epitran.
- Han script: Epitran 1.35.3 has `yue-Latn` and `cmn-Latn`, which take romanisations (Jyutping, pinyin), not characters; `xpfcorpus` 0.1.1 has no Cantonese or Mandarin (its only Chinese language is `nan`). So no G2P route for Cantonese characters was found.
- The middle part of a VoxCommunis file name names the G2P system of its lexicon (dataset card): `epi` Epitran, `xpf` the XPF Corpus, `vxc` a custom dictionary.
- Where a lexicon exists, a G2P route is only a fallback for its out-of-vocabulary words. Epitran's segmentation matches the `epi` models (Kinyarwanda, Tamil) and not the `xpf` and `vxc` ones; XPF's matches the Basque model fully and the Belarusian and Bashkir ones mostly.
- The Abkhaz lexicon covers few of the corpus words; whether that is spelling (apostrophes, case) or vocabulary is not checked.

### Kabyle and Dutch with VoxCommunis (owner, 2026-11-13)

Owner decision: Kabyle and Dutch get VoxCommunis models (revision `54d61df1ca273798563e1a48ef9d781ad2a04bc9`, CC0; Epitran is MIT), as `external` rows like Belarusian and Kinyarwanda.

| Language | Acoustic model | Lexicon | Words not in the lexicon |
| :-- | :-- | :-- | :-- |
| `kab` | `kab_vxc_acoustic20` (91,987,048 bytes, SHA-256 `d4b9034f…943e2ca0`, 73 phones, MFA 2.2.17 format) | `kab_vxc_lexicon20` (1,473,503 bytes, 54,607 words, git blob `7976f365…ece93f79`) | `spn`; no Epitran code |
| `nl` | `nl_epi_acoustic16` (61,413,210 bytes, SHA-256 `fab60f13…8e91a9f9`, 46 phones, MFA 2.2.17 format), in place of `dutch_cv` 2.0.0 | `nl_epi_lexicon17` (936,554 bytes, 26,025 words, git blob `2393f58f…4c4eb55e`) | Epitran `nld-Latn`, limited to the model's phones, appended by `align`; `spn` if it still has none |

The sizes and SHA-256 are from the Hugging Face API (`/api/datasets/pacscilab/VoxCommunis/tree/<revision>/…`, the LFS object ids of the two zips; a lexicon is stored in git, so only its blob id is published) and the downloads match them.
The four files sit on the share under `models/mfa/<kind>/<name>/<revision>/`, where `be` and `rw` sit; the rows in `mfa_models.tsv` have the URLs and checksums.
Every phone of both lexicons is in its model's inventory.

- Kabyle's 67% (84%) lexicon coverage in the table above is mostly a hyphen artefact: 2,780 of the 2,788 missing word types of Common Voice 27 contain `-` or `'` (`fell-as`). MFA looks a whole word up and then splits it at its compound markers (`-`, `‑`, `/`) and clitic markers (`'`; `montreal_forced_aligner/data.py`), after which 99.9% of the tokens are covered. So Kabyle needs no G2P, and Epitran `kab-Latn` (7% of word types fit the model) stays unused.
- Dutch's lexicon alone covers 83% to 95% of the words of FLEURS, MLS and VoxPopuli. Epitran `nld-Latn` reproduces 98.7% of the shipped lexicon, and its phones fit the model's inventory for 98.7% to 99.5% of the tokens of those three sources, so it is the fallback for the rest. The Dutch lexicon has no key with `-` or `'`, so a hyphen compound whose parts are all in the lexicon still gets a whole-word Epitran line, which MFA uses instead of splitting the word (Common Voice 376 types and 835 tokens, 0.11%; MLS 87 types and 401 tokens; VoxPopuli none); an apostrophe word such as `video's` is rescued by its line rather than lost to `spn`. It takes the code path of Kinyarwanda with one change: where a row has a dictionary and an Epitran code, `align` appends the pronunciations of the words the dictionary lacks to a copy of it (`words/<source>/<language>/lexicon.dict`) and never changes a shipped line; the manifest's `models.dictionary` keeps the shipped file's name and hash and gets an `epitran` entry with the release, the number of words built and the number left out for a phone outside the inventory.
- `kab_vxc_acoustic20.zip` has a `__MACOSX/` folder beside its model folder. MFA unpacks a zip and finds the model files only when it has exactly one top-level folder, so it stopped with `AcousticModelError: Could not find final.mdl`. `align` gives MFA a copy without such entries and leaves the placed file alone. The copy is about 101 MB (stored, not compressed) and is written into the round's temporary directory on every Kabyle MFA call, the calibration run and each batch.

Measured on `kab` and `nl` over Common Voice and MLS with these models, MFA 3.4.3 with `--num_jobs 2`, Epitran 1.35.3, on the workstation.
Each language took 200 clips in rank order, at most 10 per speaker, as in the [MFA calibration run](#mfa-calibration-run-2026-11-08). Drop shares are of the aligned clips; the failure rate is of the clips sent. This measurement ran without the numeral rule (a clip with a digit was still sent to MFA, and its `spn` phone counts in the phone-length drops), so its counts are not those of a run with the rule.

| Source, language | Failure | Fixed-rule drops | Fitted-rule drops | Kept | Calibration (clips, speakers, aligned, passing fixed rules) | Lexicon words built (left out) | `spn` share of words |
| :-- | :-- | :-- | :-- | --: | :-- | :-- | :-- |
| Common Voice `kab` | 0 (0.0%) | 6 (3.0%): phone 5, onset 1 | 12 (6.0%): rate 3, log-likelihood 9 | 182 | 200, 86, 200, 194 | none: the lexicon alone | 0.0% |
| Common Voice `nl` | 1 (0.5%) | 7 (3.5%): beam 1, word 2, phone 4 | 11 (5.5%): log-likelihood 11 | 181 | 200, 113, 199, 192 | 12 (1) | 0.0% |
| MLS `nl` | 2 (1.0%) | 30 (15.2%): beam 5, word 5, phone 17, coverage 1, onset 2 | 10 (5.1%): log-likelihood 10 | 158 | 200, 38, 198, 168 | 862 (19) | 0.3% |

- Both languages calibrated in every source run. Counting every reason and the failures, 9.0% of the Kabyle clips, 9.5% of the Common Voice Dutch clips and 21.0% of the MLS Dutch clips were lost.
- The 200-clip run took 2 min 27 s for the two Common Voice languages (calibration and one batch each) and 1 min 36 s for MLS Dutch.

### Models without a ready MFA release (owner, 2026-11-20)

Owner decision (2026-11-20): every index language has a model; Catalan gets `ca_openvad`, the model OpenVAD trains ([below](#catalan-self-trained-model-owner-2026-11-20)).
The research behind the choices, with the coverage and phone-set figures, is [`docs/project/notes/mfa-model-coverage.md`](mfa-model-coverage.md); the rows of `mfa_models.tsv` have the URLs, sizes and the checksums that are published.

| Route | Languages | Models |
| :-- | :-- | :-- |
| official trio, its own G2P | `bg`, `cs`, `uk`, `hr`, `bs`, `sr`, `zh-TW` | `bulgarian_mfa` 3.0.0 (G2P 2.0.0a), `czech_mfa` 3.3.0, `ukrainian_mfa` 3.0.0; `serbocroatian_mfa` 3.3.0 with the Latin G2P `serbocroatian_croatian_mfa` for `hr` and `bs` and the Cyrillic `serbocroatian_serbian_mfa` for `sr`; `mandarin_mfa` 3.0.0 with the `mandarin_taiwan_mfa` dictionary and G2P for `zh-TW` |
| VoxCommunis lexicon, then Epitran | `bn`, `ky`, `uz`, `mn`, `ta`, `it` | `<lang>_epi_acoustic<N>` with its lexicon (`it_vxc_acoustic17` with `lexicons/italian.dict` for Italian), Epitran `ben-Beng`, `kir-Cyrl`, `uzb-Latn`, `mon-Cyrl-bab`, `tam-Taml`, `ita-Latn` |
| VoxCommunis lexicon, then a trained G2P | `ab`, `ba`, `cv`, `cy`, `el`, `et`, `eu`, `fi`, `gn`, `hsb`, `hu`, `hy`, `ka`, `kmr`, `lg`, `ro`, `tt`, `ug` | the VoxCommunis model and lexicon the research names, G2P `<lang>_openvad` |
| HKCantonese lexicon alone | `yue` | `acoustic_model_cv19_v3` with `cv19_val_lexicon_v3` (MIT, Common Voice 19), no G2P |

- Pronunciation chain for a word not in the shipped lexicon or dictionary: first the shipped lexicon or dictionary; then Epitran for the six languages the owner put on the Epitran route (the six above; the research's share of out-of-vocabulary tokens whose phones fit the model: bn 94.7%, ky 98.1%, uz 97.1%, mn 99.1%, ta 95.3%, it 86.5%), plus `ca`, `nl` and `rw` (`lexicon.EPITRAN_CODES`); otherwise, for a word-level lexicon, a G2P model trained once per language with `mfa train_g2p` on the shipped lexicon alone, with no speaker data. An official row keeps the G2P of its release. Only one fallback runs per language. XPF is not used anywhere, because its code has no licence. A word that gets no pronunciation becomes `spn`.
- The trained G2P: the stage `just dataset train-g2p --config full --language <lang>` trains it from the placed lexicon and puts it at `$OPENVAD_DATA_DIR/models/mfa/g2p/<lang>_openvad/1/<lang>_openvad.zip`; a placed model is kept, so it is trained once per version. MFA trains in a local temporary directory (its database and temporary files stay off the share), and only the finished zip is copied to the share, through a `.partial-*` directory. Its `meta.json` gets an `openvad` field with the SHA-256 of the lexicon it was trained on and the MFA version and commit; `align` hashes the model into the models' provenance like every other model, adds that field as `trained_on`, and refuses a model whose lexicon hash is not the placed lexicon's, and before it aligns any language it names every missing one with this command.
- Cantonese: MFA has no Cantonese tokeniser and the HKCantonese lexicon has one entry per Han character, so `prepare_transcript` makes each Han character a word and keeps the rest of a token whole (`AI好` becomes `AI 好`). Cantonese has no G2P (owner, 2026-11-20): a G2P trained on a character-level lexicon cannot read an unseen character from its spelling, so the 0.2% to 0.5% of characters the lexicon lacks become `spn`. The Common Voice speakers of `zh-HK` and `yue` that are in both validation and test move whole into the split where they have more clips, ties to test ([datasets](datasets.md#common-voice)).
- Tone and pitch: the official models whose own configuration sets `use_pitch` (`serbocroatian_mfa`) carry their features, so `align` passes no option for it.
- Licence (ADR 0024, open legal question): the official models are CC BY 4.0 but were trained on GlobalPhone (ELRA) and, for `czech_mfa` and `mandarin_mfa`, on CC BY-NC-ND corpora (`serbocroatian_mfa` names no corpora; it is treated as GlobalPhone-trained). Each of those rows says so in its note. The VoxCommunis models and lexicons are CC0, and the HKCantonese models MIT.
- Test speakers in the aligners: the downloaded alignment models (VoxCommunis, HKCantonese and the official ones) were trained on Common Voice data that includes our validation and test speakers. This affects the label quality of those splits only (an aligner may align a speaker it was trained on better than an unseen one), never the VAD training data, whose speakers are train speakers. Models we train ourselves (the Catalan acoustic model) use train-split speakers only.
- Silero VAD is never used in label making or filtering, because it is the benchmark baseline: a label shaped by it would favour it in the evaluation.

### The threshold in force

The denominators: the failure rate is over the clips sent to MFA, the drop share over the clips MFA aligned; `QualityBar` is fed the failure rate over the clips sent to MFA; the drop share over the clips MFA aligned is a reported figure only.

- The bar and the failure rule are in [0025](../adr/0025-alignment-labelling.md#quality-bar-and-hand-check); the languages and pairs the build leaves out are in [0018](../adr/0018-datasets.md#speech-sources).
- Owner decision (2026-11-13): VoxPopuli is exempt from the `starts_too_early` fixed rule only, not from the speaking-rate rule, as Speech Commands is exempt from both (2026-11-06).
- Rationale: a VoxPopuli clip starts exactly at the upstream VAD onset (the first `vad` interval equals `start_time` in 100% of the rows of the raw tables), so there is no leading silence and MFA puts the first word at 0 ms; every VoxPopuli `starts_too_early` drop has `first_word_ms` 0, and in 15 of 20 decoded drops speech really is at frame 0. The calibration runs' fixed-rule drop share without the onset rule is German 29.5%, English 11.8%, Spanish 34.5%, French 18.3%, Dutch 47.5% and Polish 22.0%. Alternatives not taken: padding with session audio (that audio is untranscribed, and the [spec](../spec/dataset-construction.md#sample-cutting) pads Common Voice, FLEURS, MLS and SWC but not VoxPopuli), the upstream `vad` column as labels (those are machine labels), and dropping VoxPopuli.

### Hand check

- The hand labels are in `datasets/manual/` (see the dataset construction spec) and are scored against the MFA output of the `full` build ([0025](../adr/0025-alignment-labelling.md#quality-bar-and-hand-check)).
- `handcheck-sample` leaves the languages a configuration holds out out of its default languages.

### Machine and versions

Apple M3 Pro (12 cores, 36 GB), macOS 27.2, share over SMB; MFA 3.4.3 (`tools/montreal-forced-aligner` at `93411fc`), Kaldi `f400766`, MFA's SQLite database (`use_postgres: false`), `--num_jobs 3`; sudachipy 0.6.11, sudachidict-core 20260723, spacy-pkuseg 1.0.2, Epitran 1.35.3 (root `align` group), ffmpeg 8.1.3; OpenVAD at `84d0eff` for the runs.
Models with the versions read from them: `english_mfa` 3.1.0 (G2P `english_us_mfa` reads 2.2.6.dev1), `german_mfa` 3.0.0, `italian_cv` 2.0.0 (reads 2.0.0b9), `japanese_mfa` 3.0.0 (reads 3.0; G2P `japanese_katakana_mfa` reads 3.0.0a2.dev0), `mandarin_mfa` 3.0.0, `ca_vxc_acoustic16` at the revision above (SHA-256 `f9524605…e0e3a1`, reads 2.2.17).
For the Korean, Thai and Russian checks: python-mecab-ko 1.3.7 with python-mecab-ko-dic 2.1.1.post2 and pythainlp 5.4.0 (`tools/mfa/uv.lock`); `korean_mfa` 3.0.0 and `thai_mfa` 3.0.0 (acoustic model and G2P read 3.0 from their `meta.json`), `russian_mfa` 2.0.0a (acoustic model and G2P read 2.0.0rc4.dev19+ged818cb.d20220404). The Thai and Russian runs used the Linux workstation and `--num_jobs 2`.

## Catalan: self-trained model (owner, 2026-11-20)

No usable Catalan model exists: `ca_vxc_acoustic16` with an Epitran `cat-Latn` lexicon did not calibrate in the calibration run, because most Epitran phones are outside its inventory ([MFA calibration run](#mfa-calibration-run-2026-11-08)).
The owner chose to train one on our own Common Voice data, with train-split speakers only, at most 10 h per speaker and about 100 h in all, on the CPU, and with a generalisation check.

- Command: `OPENVAD_STAGE_DIR=<local dir> just dataset train-model --config full --language ca`, or `--work-dir <local dir>` (`dataset/train_model.py`). It places `$OPENVAD_DATA_DIR/models/mfa/acoustic/ca_openvad/v1/ca_openvad.zip`, which the `external` row `ca_openvad` `v1` of `mfa_models.tsv` names, and `ca_openvad.zip.provenance.json` beside it. A placed release is never overwritten; a new model is a new release.
- Train-only rule: the corpus is the Common Voice 27.0 clips of the build's index whose split is `train`. The index keeps train speakers apart from validation and test speakers, across languages too, so the model never hears an index validation or test speaker. `plan` re-splits Catalan afterwards ([ADR 0018](../adr/0018-datasets.md), owner, 2026-11-24), so part of the build's Catalan validation and test comes from index train speakers the model heard; this is accepted and not re-aligned. Downloaded models (VoxCommunis, `*_mfa`) were trained on Common Voice data that includes our validation and test speakers; a self-trained one is not.
- Clips whose transcript never reaches MFA in `align` are left out: no transcript, a numeral (`has_numeral`), or nothing left after `prepare_transcript`.
- Cap: each speaker keeps its leading clips in rank order within 10 h, a cap of this corpus alone (the build's speaker cap is a separate 8 h), so a few prolific voices do not make the model. The first clip that would exceed 10 h ends the speaker, as in the build's cap. In the full build's index Catalan train has 2,273,853 clips, 3,346.6 h and 26,225 speakers; its largest speaker has 272.5 h, 255 speakers have at least 1 h, and the 10 h cap leaves 2,173.9 h.
- Subset: of the capped clips, those with the lowest `_blake2_64(str(global_seed), "mfa-train", clip_id)` within 100 h. The same index and seed give the same corpus; the provenance records the clip count, a digest of the clip ids, the hours and the speakers.
- Lexicon: Epitran `cat-Latn` over the words of the corpus as `prepare_transcript` sends them and lower-cased as MFA folds them, built by the code `align` uses (`align.lexicon_words`, `lexicon.build_lexicon`). With no model yet there is no inventory to limit it to, so the model's phones are the lexicon's phones. At alignment `align` builds the Epitran lexicon again from the clips it aligns and keeps the words whose phones are in the model's inventory, so training and alignment have one pronunciation source; a word with a phone that no training word had is left out and becomes `spn`. Words Epitran gives no phone become `spn` in training too.
- Corpus and work files: the clips are decoded as `align` decodes them (16 kHz PCM WAV cut to offset and duration, one folder per speaker for fMLLR, with the prepared transcript as `.lab`), into the local work directory, never the share, because of its IOPS limit. 100 h of WAV is about 11.5 GB, and MFA's features and alignments sit beside it in the same directory; the directory is emptied after the run.
- Why the CPU: MFA trains GMM-HMMs with Kaldi and has no GPU path ([Speed and hardware](#speed-and-hardware)). `mfa train` runs with `--clean` and `-j 12`, pinned because Kaldi's accumulation is split by job (12 is the physical core count of the reference workstation), and MFA's default training configuration (monophone, triphone, LDA, three SAT passes, pronunciation probabilities).
- Reproducibility: MFA picks its training subsets with SQL `random()` (`corpus/base.py`, MFA 3.4.4), so a retrained model is not bitwise the same. As with the alignment, the placed model is the anchor: its SHA-256 is in the provenance and in every words manifest that uses it.
- Provenance (`ca_openvad.zip.provenance.json`): OpenVAD commit and dirty flag (read before the run), MFA version and commit, the stage's command line and MFA's, the job count, host and CPU model, start, end and wall seconds, the seed, the configuration, the SHA-256 of the index file read, source, language and split, the cap and the target hours, the clip count and digest, the `decode_failed` count, the hours, the speakers, the lexicon (Epitran code and release, word count, SHA-256) and the SHA-256 of the placed copy of the model. The sorted clip ids, one per line, are `ca_openvad.zip.clips.txt` beside it.
- Failure: the language's row must name `ca_openvad` `v1`, and Epitran must load, before anything is decoded. The release folder is filled as `ca_openvad/.v1.partial/` and renamed into place, so `align` never sees half a release, and a partial folder left by a failed placement is replaced by the next run. A run that fails after the decode (MFA, or the placement) keeps the work files (MFA's logs, the corpus, any trained zip) as `ca_openvad-failed-<UTC time>/` in the work directory and names that folder in the error; only a placed model empties the work directory.
- Calibration on a sample of up to 3,600 clips per source: Common Voice 3,600 clips sent, 3,597 aligned, failure rate 0.08%, drop share 1.31%; FLEURS 2,914 sent, 2,913 aligned, failure rate 0.03%, drop share 2.78%. A full align of Catalan sends about 2,516 h of Common Voice to MFA, after `align`'s own bound of 30 h per speaker (above the build's 8 h) and without reserved speakers.
- Generalisation check: `just dataset train-model-check --config full --language ca` prints, over the finished batches of the Common Voice alignment, the share of the clips sent to MFA that `low_loglik` and the fixed rules dropped, for train and for validation, and names the owner when validation is more than 5 percentage points above train. A model that fits its training speakers better than new ones shows up there. It reports only. The speaking-rate rule is not counted, because it judges the speaker's rate, not the model's fit.
- Measured (`-j 12`, the provenance record): wall time 9,929 s (2 h 45 min) on the reference workstation, 66,589 clips, 100.0 h, 13,121 speakers, no clip that failed to decode, 54,489 lexicon words. Not measured: the model's quality, which the calibration, the bar and the hand check judge as for every language.

## Ready-made TextGrids (owner ruling, 2026-11-21)

Two public sets of word TextGrids exist for our corpora.
Ruling: a ready-made TextGrid becomes the source of the labels only if it is hand labelled or more accurate than our MFA output; otherwise MFA stays and the owner gets a comparison report, and decides per language.
Neither set is hand labelled, so MFA stays the label source and the stage `ready-compare` makes the report.

- **VoxCommunis** (`pacscilab/VoxCommunis`, CC0, revision `54d61df1ca273798563e1a48ef9d781ad2a04bc9`): the word and phone TextGrids of the validated Common Voice clips, "extracted directly from the final acoustic model" of each language (Ahn and Chodroff 2022, section 3), an MFA GMM-HMM trained with default settings on the same data it then aligns. The only manual work in the paper is on lexicon entries. The paper has no boundary evaluation. Silence is an empty text.
- **FLEURS TextGrids** (`mahesh27/fleurs-textgrids`): CTC segmentation with a fine-tuned MMS-300M phoneme model, so automatic and not scorable against our hand labels (no FLEURS clip is hand labelled). It is out of scope: nothing fetches it and the report does not read it (owner, 2026-11-21).
- Catalan is not fetched (owner, 2026-11-21): its VoxCommunis model is defective and ours is `ca_openvad`.

`just fetch voxcommunis` keeps the zips of the 35 languages of `VOXCOMMUNIS_ARCHIVES` (about 3.5 GB) under `datasets/raw/voxcommunis/textgrids/`, unpacked never (`zipfile` reads a member; unpacking would write millions of small files to the share).

`just dataset ready-compare --config <build> [--per-language N] [--languages a,b]` reads the archives, the hand labels in the store and the words tables of the build, and writes `ready-report.json` and `ready-report.md` into `work/<build>/handcheck/` (an earlier report that differs is kept as `ready-report.<date>.json`). It writes nothing else and changes no label. It uses the metric of ADR 0025 unchanged, through the functions of the hand check: gap rule with the G of the build, 10 ms frames, the clip's mask applied to both sides, onsets and offsets paired and counted within 20 and 50 ms.

- **Accuracy:** for each hand-labelled Common Voice clip that the archive covers and our words tables hold, the frame agreement of VoxCommunis with the hand label and that of our MFA labels with it, the paired difference (VoxCommunis minus ours, pooled frames) with a 95% bootstrap interval over clips (5,000 seeded resamples), per language and pooled. Clips of MLS and VoxPopuli, and of languages with no archive (German, English), have no ready set and are counted.
- **Agreement:** for every language with an archive and words tables, the frame agreement and the boundary offsets between our labels and VoxCommunis on a seeded sample (500 clips per language by default, `--per-language 0` for every clip both hold), the signed median offset of the first onset and the last offset, and the number of clips the archive lacks or could not read. It covers only the clips that passed our drop rules (the words tables hold no others), so it says nothing about the clips we dropped. A language below 90% frame agreement or with a median offset beyond 30 ms is flagged for the owner.

How to read the figures: for the languages whose model is the VoxCommunis acoustic model itself (the report marks them `same`; the model is the one in the align manifest of the build, and `(tsv)` marks a language whose manifest has none, so `mfa_models.tsv` answered), the archive and our output come from one model. They differ in how it was run: VoxCommunis aligned with the model trained on all speakers and with a lexicon that covers every word of its transcripts, while we run `mfa align` in batches per speaker with our fallback for unknown words. The comparison then measures that difference, not two aligners. For the others (`other`, including Spanish, French, Japanese and Polish, which use the official `*_mfa` models) it compares two aligners. In neither case is VoxCommunis a ground truth: the hand labels are the only gold.

Result (`just dataset ready-compare --config full` at commit `0ebab69`; the report is `ready-report.md` in `work/openvad-v1/handcheck/`):

- **Accuracy:** on the 99 hand-labelled Common Voice clips that the archives cover (es, fr, it, ja, nl, pl), VoxCommunis agrees with the hand labels on 98.19% of the frames and our MFA output on 98.22%, a paired difference of -0.03 points (95% bootstrap interval -0.20 to +0.13): no significant difference. No per-language interval clearly excludes zero: nl +0.01 points (+0.00 to +0.04; 16 of 17 clips tie), pl -0.38 (-0.94 to +0.00); ja (-0.52) also leans towards ours.
- **Agreement:** on the 34 languages with words tables (500 clips each) the pooled frame agreement is 99.27%, and the languages that use the VoxCommunis model itself mostly reach 99.7% to 99.99%. hy is the outlier (93.78%, median last offset +90 ms): the VoxCommunis grids keep the Armenian full stop U+0589 on the last word, the lexicon has no entry for it, so the word becomes `spn` and swallows the trailing silence. Our `prepare_transcript` strips the mark, so our last word ends where the audio does; ours is the better label there (audio energy supports it; no hy clip is hand labelled).
- **Dutch:** with `nl_epi_acoustic16` the gap is +0.01 points and the agreement 99.89%.

Ruling (owner, 2026-11-21): MFA labels every language and no ready-made TextGrid becomes a label. `ready-compare` stays a read-only report.

## Not verified

- Which MMS variant Rousso et al. 2024 evaluated (ASR output or `MMS_FA`), and that their MFA model is `english_us_arpa`.
- That the `MMS*` row of the MFA 2026 paper comes from `word_align_w2v2.py`.
- The ARPA 3.0 word boundary error behind the mfa-models benchmark text.
- The MFA models used by Weber et al. 2026 for German and Dutch, and the cause of MFA's Dutch result; that paper's acceptance at Interspeech 2026.
- Whether `acoustic/arabic.zip` is usable.
- Which MFA version trained the VoxCommunis models other than `ca_vxc_acoustic16`, `kab_vxc_acoustic20` and `nl_epi_acoustic16`, which are 2.2.17 or its format.
- Versions of the `*_mfa` Hugging Face models other than Polish, Swahili, German and English.
- MFA handling of abbreviations. Digits do not reach MFA (numerals, under Text normalisation); none of the 1,200 clips of the calibration run has a digit in its transcript.
- A literal `<unk>` in a transcript through `mfa align`; since a clip with a digit is not sent, none reaches it, and only `_with_lexicon` reads the `<unk>`s that `prepare_transcript` makes, to skip them. Run through the four tokenisers alone (MFA 3.4.3, one sentence each), Korean and Mandarin keep it as a word of its own, the Thai tokeniser glues it to the preceding word (`ฉันมี <unk> แมว` becomes `ฉัน มี<unk> แมว`) and the Japanese one splits it into `<` and `unk>`.
- uroman's romanisation of Cantonese; whether Adyghe, Kabardian and Puno Quechua were in `MMS_FA` training data; which FLEURS splits it saw.
- `MMS_FA` CPU throughput.
- The XPF licence; the long-term hosting of the `MMS_FA` weights.
- Whether labels made with CC BY-NC weights carry obligations.
- The agreement numbers in Kraljevski et al. 2015.

## Sources

- MFA repository, releases and docs sources: <https://github.com/MontrealCorpusTools/Montreal-Forced-Aligner> (`docs/source/user_guide/configuration/global.rst`, `dictionary.rst`, `troubleshooting.rst`, `workflows/alignment.rst`, `models/model_versions.rst`, `implementations/alignment_analysis.md`, `implementations/fine_tune.md`, `concepts/hmm.md`, `changelog/changelog_3.4.rst`, `installation.rst`, `montreal_forced_aligner/command_line/utils.py`, `config.py`); rendered at <https://montreal-forced-aligner.readthedocs.io>.
- mfa-models repository, model cards and benchmarks: <https://github.com/MontrealCorpusTools/mfa-models> (`docs/source/benchmarks/english_alignments.md`, `docs/source/_static/benchmarks/word_alignment.csv`); <https://mfa-models.readthedocs.io>.
- MFA models on Hugging Face: <https://huggingface.co/MontrealCorpusTools>.
- McAuliffe et al. 2017, "Montreal Forced Aligner: Trainable Text-Speech Alignment Using Kaldi", Interspeech 2017: <https://www.isca-archive.org/interspeech_2017/mcauliffe17_interspeech.pdf>.
- McAuliffe et al. 2026, "Montreal Forced Aligner and the state of speech-to-text alignment in 2026", Interspeech 2026: <https://www.isca-archive.org/interspeech_2026/mcauliffe26_interspeech.pdf>; scripts: <https://github.com/MontrealCorpusTools/mfa-interspeech2026>.
- McAuliffe 2021, "Update on Montreal Forced Aligner performance": <https://memcauliffe.com/update-on-montreal-forced-aligner-performance.html>.
- Pratap et al. 2023, "Scaling Speech Technology to 1,000+ Languages": <https://arxiv.org/abs/2305.13516>.
- fairseq MMS README and data preparation: <https://github.com/facebookresearch/fairseq/tree/main/examples/mms>; language coverage: <https://dl.fbaipublicfiles.com/mms/misc/language_coverage_mms.html>.
- torchaudio source: <https://github.com/pytorch/audio> (`src/torchaudio/pipelines/_wav2vec2/impl.py`, `aligner.py`, `utils.py`, `src/torchaudio/functional/_alignment.py`, `examples/tutorials/ctc_forced_alignment_api_tutorial.py`, `forced_alignment_for_multilingual_data_tutorial.py`, `README.md`).
- torchaudio docs: <https://docs.pytorch.org/audio/main/generated/torchaudio.pipelines.MMS_FA.html>, <https://docs.pytorch.org/audio/main/generated/torchaudio.functional.forced_align.html>.
- torchaudio release notes 2.8.0 to 2.11.1: <https://github.com/pytorch/audio/releases>; maintenance plan: <https://github.com/pytorch/audio/issues/3902>.
- Hwang et al. 2023, "TorchAudio 2.1": <https://arxiv.org/abs/2310.17864> (describes the CUDA `forced_align`, no boundary evaluation).
- Rousso et al. 2024, "Tradition or Innovation: A Comparison of Modern ASR Methods for Forced Alignment", Interspeech 2024: <https://arxiv.org/abs/2406.19363>.
- Huang et al. 2024, "Less peaky and more accurate CTC forced alignment by label priors": <https://arxiv.org/abs/2406.02560>.
- Weber et al. 2026, "Multilingual Word-Level Forced Alignment with Self-Supervised Representations and Learned Dynamic Programming": <https://arxiv.org/abs/2606.10675>.
- uroman: <https://github.com/isi-nlp/uroman>, <https://pypi.org/project/uroman/>.
- `ctc-forced-aligner`: <https://github.com/MahmoudAshraf97/ctc-forced-aligner>; weights: <https://huggingface.co/MahmoudAshraf/mms-300m-1130-forced-aligner>.
- `facebook/mms-1b-all`: <https://huggingface.co/facebook/mms-1b-all>.
- VoxCommunis: <https://huggingface.co/datasets/pacscilab/VoxCommunis>, <https://osf.io/t957v/>; Ahn and Chodroff 2022, LREC: <http://www.lrec-conf.org/proceedings/lrec2022/pdf/2022.lrec-1.566.pdf>.
- Epitran: <https://github.com/dmort27/epitran>; XPF: <https://github.com/CohenPr-XPF/XPF>.
- LibriSpeech alignments (Lugosch): <https://zenodo.org/records/2619474>; CorentinJ: <https://github.com/CorentinJ/librispeech-alignments>.
- Stylianou et al., "LibriVAD", Computer Speech & Language 102, article 102043, doi 10.1016/j.csl.2026.102043; preprint arXiv 2512.17281: <https://arxiv.org/abs/2512.17281>.
- Kraljevski et al. 2015, "Comparison of forced-alignment speech recognition and humans for generating reference VAD": <https://www.isca-archive.org/interspeech_2015/kraljevski15_interspeech.html>.
