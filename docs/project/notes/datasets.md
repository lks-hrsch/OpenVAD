# Datasets

Measured numbers and source facts for every dataset OpenVAD uses.

Decisions are in the ADRs: sources, roles, composition and splits in [0018](../adr/0018-datasets.md), the labels of each source in the [spec](../spec/dataset-construction.md#labels), the Small and Medium tiers in [0028](../adr/0028-small-tier.md) and [0029](../adr/0029-medium-tier.md), experiment stages and the dev subset for early stopping in [0017](../adr/0017-experiment-budget.md), benchmarks, test pools and thresholds in [0020](../adr/0020-evaluation-benchmarks.md), licence policy and data location in [0024](../adr/0024-training-data-licence-policy.md), forced-alignment labelling in [0025](../adr/0025-alignment-labelling.md).
What each fetcher downloads, and each licence, is in [`data/README.md`](../../../data/README.md).
Aligners and the model per language are in [`forced-alignment.md`](forced-alignment.md), per-clip quality tools in [`speech-quality.md`](speech-quality.md).

## Rules

- At most 8 h per speaker in each dataset, to ensure speaker diversification and no overfitting ([0018](../adr/0018-datasets.md#cap-and-quotas)).
- The tiers Small, Medium, Large and Big are nested, each a superset of the one below, Big is the whole pool, and each has a train, validation (dev) and test split; Large is not defined yet ([0018](../adr/0018-datasets.md), [0028](../adr/0028-small-tier.md), [0029](../adr/0029-medium-tier.md)).
- The built set is one Parquet file per dataset and split (train, test, validation) (`<source>-<split>.parquet`, ...), each dataset planned, built and published on its own; the layout is in the [spec](../spec/dataset-construction.md#layout).
- Every other rule is in an ADR: public data, no redistribution, where the data lives and what never enters training in [0024](../adr/0024-training-data-licence-policy.md); splits per source and the VOiCES speaker drop in [0018](../adr/0018-datasets.md), the CallHome mask in the [spec](../spec/dataset-construction.md#labels); 10 ms frames and the dominant speaker in [0022](../adr/0022-frame-labels.md); results per dataset only in [0018](../adr/0018-datasets.md) and [0020](../adr/0020-evaluation-benchmarks.md).

## Use per dataset

What each source feeds; the benchmarks and test pools are defined in [0020](../adr/0020-evaluation-benchmarks.md), the reference systems in [0003](../adr/0003-isolated-benchmark-adapters.md).

| Dataset | Train | Dev | Test | Benchmark or noise |
| --- | --- | --- | --- | --- |
| LibriSpeech | source of LibriVAD and Picovoice only | `dev-clean` reaches validation through LibriVAD only | `test-clean` reaches test through LibriVAD only | benchmark: `test-clean` (test-grid); never read directly |
| LibriSpeech alignments (Zenodo 2619474) | labels for VOiCES | labels for VOiCES | labels for VOiCES | labels for the `test-clean` benchmark; `train-clean-360` alignments kept for the VOiCES speakers, though that audio is not fetched |
| Common Voice 27.0 | validated clips of speakers outside dev and test, augmented | official dev | official test | |
| SWC 2.0 | by reader 80%, augmented | 10% | 10% | |
| MLS | official train, augmented | official dev | official test | |
| VoxPopuli (transcribed) | own split by speaker, 80%, unmodified; rows without a speaker ID too | 10% | 10% | |
| AMI (IHM) | full-corpus-ASR train, unmodified | official | official | |
| CallHome (TalkBank mirror) | by call, 80%, unmodified, 16 kHz files with 8 kHz content (`narrow_native`) | 10% | 10% | |
| FLEURS | official train, augmented | official dev | official test | |
| Speech Commands v0.02 | official, unmodified | official | `testing_list.txt` (11,005 clips) | |
| VOiCES devkit | by speaker, 80%, unmodified; 64 `train-clean-100` speakers train only, 12 `dev-clean` speakers dropped | 10% | 10% | |
| MUSAN | noise only, sorted into the nine categories by keyword | noise only | noise only | noise, every file; music is not used |
| DEMAND | noise, 6 scenes (DWASHING, NFIELD, OHALLWAY, PCAFETER, SPSQUARE, TCAR) | noise, 6 scenes (DKITCHEN, NPARK, OOFFICE, PRESTO, STRAFFIC, TBUS) | noise, 6 scenes (DLIVING, NRIVER, OMEETING, PSTATION, SCAFE, TMETRO) | noise |
| WHAM! noise | `tr` (City) | `cv` (City) | `tt` (City; proposed, as in LibriVAD) | noise |
| BUT ReverbDB, OpenSLR 28 | room impulse responses, the 25 physical rooms split 21/2/2 by hash | same | same | |
| LibriVAD `medium` | train split as generated (NonConcat and Concat), through the OpenVAD tiers; English's only source in Small and Medium | val split generated from `dev-clean`, validation only | test split as generated, never trained on | benchmark: test split |
| LibriVAD `small` | train split unused; in no OpenVAD tier ([0018](../adr/0018-datasets.md#sources-and-treatment)) | | | benchmark: test split, an independent benchmark row ([0020](../adr/0020-evaluation-benchmarks.md)) |
| AVA-Speech | | | | benchmark |
| Fearless Steps Phase 4 | | | | benchmark; dev split for a second operating point |
| Picovoice voice-activity-benchmark | | | | benchmark |
| Simsamu | | | | benchmark (8 kHz) |

Dev conditions are drawn like train, with WHAM! `cv` as the City noise and the validation scenes of DEMAND.
Babble in dev and test comes from dev and test speakers.
Noise categories and shares are in the [spec](../spec/dataset-construction.md#acoustic-mix-augmented-sources); the room impulse responses are in [Per-source facts](#room-impulse-responses).

### Split separation

What separation each source can guarantee between train, validation and test ([0018](../adr/0018-datasets.md#splits)):

| Source | Separation |
| --- | --- |
| Common Voice | train is speaker-disjoint from validation and test in every language, not sentence-disjoint; validation and test are speaker-disjoint within a language |
| MLS, AMI, Speech Commands, VOiCES | speaker-disjoint |
| FLEURS | speaker-disjoint per the FLEURS paper; no speaker IDs, so not checkable |
| VoxPopuli | speaker-disjoint for rows with an ID; `None` rows cannot be checked against dev and test, and the cap cannot apply to them |
| SWC | by reader |
| CallHome | by call; no speaker IDs across calls, so not checkable by speaker |
| LibriVAD | by LibriSpeech split |

## Pool

Train hours are audio hours of the raw splits, before the speaker cap, speech only where marked (AMI, CallHome, Speech Commands, SWC); LibriVAD counts the audio of its unique utterances, and SWC counts all splits.
Speakers count all splits, train only where marked.
Numbers marked ≈ are estimates.
Indexed, kept and sample hours per source in the current build are under [Hours per source](#hours-per-source).

| Source | Languages | Speakers (all splits; train where marked) | Train hours (audio; speech where marked) | Rendered |
| --- | --- | --- | --- | --- |
| Common Voice 27.0 | 53 locales | 279,016 (validated clips, summed over the locales) | 18,155.0 h | augmented |
| MLS | 7: DE, FR, ES, IT, NL, PT, PL | 562 (train) | 6,027.0 h | augmented |
| VoxPopuli transcribed | 13: EN 468, DE 226, FR 181, ES 132, PL 88, IT 74, RO 71, HU 49, CS 48, NL 43, HR 34, FI 22, ET 2 | 1,880 IDs (a speaker heard in several languages counts once), plus 82,737 clips without an ID | 1,438.0 h: the speakers drawn into train (80% by hours), plus the 258.0 h of `None` rows (EN 196.6, FR 28.2, DE 15.8; train only) | as is |
| SWC | 3: EN, DE, NL | 845 reader names | 516.9 h of aligned words, all splits: EN 184.1, DE 254.2, NL 78.6 | augmented |
| FLEURS | 42 languages | unknown (no speaker IDs) | 397.6 h (measured) | augmented |
| LibriVAD `medium` | EN | 251 (train) | 10.1 h of unique utterances (2,854, every 10th of `train-clean-100`, 54 mixtures each) | 545.9 h NonConcat, 648.4 h Concat after the label drops (680 h generated) |
| AMI IHM | EN | 152 (train) | 75.8 h speech (word-timing union per headset) | as is |
| CallHome | EN, DE, ES, JA, ZH | 513 calls, 1,220 speaker labels (train, after the [deny-list](#callhome)) | 77.4 h audio; 69.2 h speech before the ±0.25 s mask, 48.0 h outside it | as is |
| Speech Commands v0.02 | EN | 2,618 (2,112 train) | ≈ 15 h speech (estimate) in 23.2 h audio (84,843 words and 6 background-noise recordings) | as is |
| VOiCES devkit | EN | 300 (re-recorded LibriSpeech), 288 after the drop | 2.6 h unique (600 utterances; 83.9 h of re-recordings in the devkit) | as is |

- Which languages and pairs the build leaves out is in [0018](../adr/0018-datasets.md#speech-sources).
- The [language table](#language-table) has 54 languages: Common Voice's 53 locales give 52, and FLEURS adds Bosnian and Croatian.
  All but Abkhaz and Bosnian have kept audio.
- Common Voice speakers are the distinct `client_id` values in each locale's `validated.tsv`, summed over the 53 locales, so a person who recorded in two locales counts twice.
- The Common Voice and MLS rows use the raw splits and the per-locale rule of `split_stats`. Our splits also hold speakers out across languages ([0018](../adr/0018-datasets.md#splits)): a Common Voice `client_id` in the dev or test of any locale is not train in another, and an MLS train speaker found in the dev or test of any language is held out. The indexed hours of the build per source and language are in the [language table](#language-table), and the MLS train hours in our splits are in [MLS](#mls).

### Hours per source

Pool total: 29,289.8 indexed hours, 16,741.8 kept hours, 31,189.0 sample hours, 52 languages with kept audio; English is 27.1% of the kept hours and the five largest languages 62.3%.
The figures are those of a full plan (config `5bf72501`, re-split `b3c437eb`, commit `07fad01`) with every pair over the bar taken out by the failure rates of the full build's align manifests.
A pair taken out this way still uses its speakers' 8 h allowance, so a plan that applies the bar itself, as plan config `ddb76c7e` does, can keep slightly more of the same speakers in their other languages; the pool figures here are not that plan's.
Shares are of the pool total; the last column gives kept hours per language, largest first.

| Source | Kind of speech | Languages (indexed / kept) | Indexed h | Share | Kept h | Share | Sample h | Kept h per language |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Common Voice Scripted Speech 27.0 | crowd-sourced read sentences: volunteers read short prompts on their own devices, so the clips carry device and room noise | 52 / 50 | 18,412.4 | 62.9% | 12,595.1 | 75.2% | 25,060.3 | en 2,072.4, ca 1,969.2, rw 1,087.6, be 1,072.0, de 931.8, fr 791.0, es 416.9, eu 405.7, ug 315.7, ja 314.1, lg 289.3, it 264.7, kab 264.4, sw 263.7, yue 217.7, ru 198.5, ka 148.5, ba 131.5, pl 124.3, pt 110.8, ta 105.6, th 104.9, hu 99.1, cy 94.8, nl 87.1, uk 82.0, tr 79.2, bn 63.7, uz 61.3, cs 59.5, kmr 55.0, zh-TW 49.2, mn 40.0, et 40.0, hy 32.7, sv 28.6, ky 24.7, tt 17.8, ro 17.3, el 14.0, bg 13.2, fi 7.4, vi 7.1, sr 6.0, ha 4.1, hsb 3.0, cv 2.7, gn 2.5, ko 2.0, kk 0.5, ab 0, zh 0 |
| MLS (Multilingual LibriSpeech), 7 languages | read audiobooks from LibriVox, few narrators with many hours each | 7 / 4 | 6,046.0 | 20.6% | 698.8 | 4.2% | 1,892.6 | de 336.0, fr 219.6, it 108.4, pt 34.9, es 0, nl 0, pl 0 |
| VoxPopuli, transcribed part | European Parliament speeches, semi-spontaneous | 13 / 9 | 1,733.8 | 5.9% | 932.0 | 5.6% | 932.0 | en 429.3, de 166.5, fr 155.7, ro 59.9, hu 38.3, nl 33.8, cs 30.1, fi 16.3, et 2.0, it 0, hr 0, es 0, pl 0 |
| LibriVAD `medium` | a public VAD set: LibriSpeech read utterances mixed with noise, NonConcat and Concat; every 10th utterance of `train-clean-100`, 54 mixtures each | 1 / 1 | 1,319.4 | 4.5% | 1,319.4 | 7.9% | 1,319.4 | en 1,319.4; of it 1,194.3 train (10.1 h of unique utterances), 60.7 validation (from `dev-clean`), 64.5 test (from `test-clean`) |
| SWC (Spoken Wikipedia Corpora) | Wikipedia articles read aloud by volunteers, long recordings with word alignments; only aligned words are speech | 3 / 3 | 611.1 | 2.1% | 401.5 | 2.4% | 985.8 | de 189.3, en 187.4, nl 24.7 |
| FLEURS | the same FLoRes sentences read by native speakers in every language, so content is controlled across languages | 42 / 26 | 562.8 | 1.9% | 192.7 | 1.2% | 396.5 | pt 10.2, hy 9.6, ha 9.5, fr 9.5, sr 9.3, sw 9.1, pl 9.1, fi 8.9, ca 8.7, tr 8.2, uk 8.1, it 8.1, vi 7.9, lg 7.7, et 7.4, th 7.3, de 7.2, sv 7.0, ko 6.1, en 6.0, ka 5.8, hr 5.6, zh 5.1, ja 4.4, be 3.6, cs 3.3, hu 0, yue 0, ta 0, bn 0, bg 0, bs 0, ky 0, nl 0, ro 0, el 0, es 0, kk 0, uz 0, cy 0, ru 0, mn 0 |
| AMI, individual headsets | spontaneous meetings with manual word timings; the wearer is the speaker, the others crosstalk | 1 / 1 | 397.2 | 1.4% | 397.2 | 2.4% | 397.2 | en 397.2 (93.1 h of it speech) |
| CallHome, TalkBank mirror | unscripted telephone conversations between native speakers, 8 kHz content | 5 / 5 | 97.0 | 0.3% | 97.0 | 0.6% | 97.0 | en 20.3, zh 20.3, es 19.2, ja 18.7, de 18.4 |
| VOiCES devkit | far-field re-recordings of LibriSpeech utterances in real rooms, with distractor noise | 1 / 1 | 81.2 | 0.3% | 81.2 | 0.5% | 81.2 | en 81.2, re-recordings of 2.6 h of unique speech |
| Speech Commands v0.02 | one-second spoken keywords from many speakers | 1 / 1 | 28.9 | < 0.1% | 26.9 | 0.2% | 26.9 | en 26.9 |

- The indexed hours are not the upstream size. What `index` leaves out before them: Common Voice and MLS train clips of speakers in any dev or test (1,149,714 and 23,155 clips); SWC's six 8 kHz articles and 151 articles without a reader (23.2 h); 16 Spanish CallHome calls without speech; 9,532 duplicate VoxPopuli IDs.
- Through the 8 h speaker cap alone, before the bar, MLS falls from 6,046.0 to 915.2 kept h: it has few narrators with hundreds of hours each (Dutch 52 speakers, 1,579.8 indexed h, 69.7 kept at the cap).
- Generated and re-recorded sources repeat their speech: LibriVAD `medium` train is 1,194.3 h of audio but 10.1 h of unique utterances, and VOiCES is 81.2 h of 2.6 h. So 1,400.6 of English's 4,540.1 kept h are mixtures and re-recordings of far less unique speech.

### Language table

52 languages have kept audio; Abkhaz and Bosnian have indexed audio only.
Five languages (English, Catalan, German, French, Kinyarwanda) hold 62.3% of the kept hours, and English alone 27.1%.
46 languages have more than 10 kept h; the other six have less, Kazakh only 0.5 h.
Sample hours are those of all three splits.
Sorted by kept hours.

| Code | Language | Indexed h | Share | Kept h | Share | Sample h | Kept h per source |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| en | English | 5,207.3 | 17.8% | 4,540.1 | 27.1% | 6,861.5 | CV 2,072.4, LibriVAD 1,319.4, VoxPopuli 429.3, AMI 397.2, SWC 187.4, VOiCES 81.2, Speech Commands 26.9, CallHome 20.3, FLEURS 6.0 |
| ca | Catalan | 3,414.0 | 11.7% | 1,977.9 | 11.8% | 3,831.8 | CV 1,969.2, FLEURS 8.7 |
| de | German | 3,822.7 | 13.1% | 1,649.3 | 9.9% | 3,550.8 | CV 931.8, MLS 336.0, SWC 189.3, VoxPopuli 166.5, CallHome 18.4, FLEURS 7.2 |
| fr | French | 2,260.8 | 7.7% | 1,175.8 | 7.0% | 2,269.1 | CV 791.0, MLS 219.6, VoxPopuli 155.7, FLEURS 9.5 |
| rw | Kinyarwanda | 1,820.1 | 6.2% | 1,087.6 | 6.5% | 2,189.9 | CV 1,087.6 |
| be | Belarusian | 1,755.5 | 6.0% | 1,075.7 | 6.4% | 2,179.5 | CV 1,072.0, FLEURS 3.6 |
| es | Spanish | 1,693.8 | 5.8% | 436.1 | 2.6% | 870.3 | CV 416.9, CallHome 19.2, VoxPopuli 0, MLS 0, FLEURS 0 |
| eu | Basque | 462.6 | 1.6% | 405.7 | 2.4% | 809.1 | CV 405.7 |
| it | Italian | 701.4 | 2.4% | 381.2 | 2.3% | 888.2 | CV 264.7, MLS 108.4, FLEURS 8.1, VoxPopuli 0 |
| ja | Japanese | 389.9 | 1.3% | 337.3 | 2.0% | 636.3 | CV 314.1, CallHome 18.7, FLEURS 4.4 |
| ug | Uyghur | 393.1 | 1.3% | 315.7 | 1.9% | 642.1 | CV 315.7 |
| lg | Luganda | 448.2 | 1.5% | 297.0 | 1.8% | 604.7 | CV 289.3, FLEURS 7.7 |
| sw | Swahili | 360.0 | 1.2% | 272.8 | 1.6% | 595.5 | CV 263.7, FLEURS 9.1 |
| kab | Kabyle | 524.1 | 1.8% | 264.4 | 1.6% | 456.7 | CV 264.4 |
| yue | Cantonese | 266.1 | 0.9% | 217.7 | 1.3% | 394.8 | CV 217.7, FLEURS 0 |
| ru | Russian | 229.4 | 0.8% | 198.5 | 1.2% | 418.9 | CV 198.5, FLEURS 0 |
| pt | Portuguese | 289.8 | 1.0% | 155.9 | 0.9% | 320.7 | CV 110.8, MLS 34.9, FLEURS 10.2 |
| ka | Georgian | 247.0 | 0.8% | 154.3 | 0.9% | 348.8 | CV 148.5, FLEURS 5.8 |
| nl | Dutch | 1,796.8 | 6.1% | 145.7 | 0.9% | 265.1 | CV 87.1, VoxPopuli 33.8, SWC 24.7, FLEURS 0, MLS 0 |
| hu | Hungarian | 205.8 | 0.7% | 137.5 | 0.8% | 238.6 | CV 99.1, VoxPopuli 38.3, FLEURS 0 |
| pl | Polish | 370.4 | 1.3% | 133.4 | 0.8% | 262.6 | CV 124.3, FLEURS 9.1, VoxPopuli 0, MLS 0 |
| ba | Bashkir | 238.8 | 0.8% | 131.5 | 0.8% | 239.9 | CV 131.5 |
| th | Thai | 158.3 | 0.5% | 112.1 | 0.7% | 206.7 | CV 104.9, FLEURS 7.3 |
| ta | Tamil | 232.8 | 0.8% | 105.6 | 0.6% | 236.0 | CV 105.6, FLEURS 0 |
| cy | Welsh | 123.9 | 0.4% | 94.8 | 0.6% | 177.2 | CV 94.8, FLEURS 0 |
| cs | Czech | 142.9 | 0.5% | 92.9 | 0.6% | 151.0 | CV 59.5, VoxPopuli 30.1, FLEURS 3.3 |
| uk | Ukrainian | 103.3 | 0.4% | 90.1 | 0.5% | 176.8 | CV 82.0, FLEURS 8.1 |
| tr | Turkish | 124.9 | 0.4% | 87.4 | 0.5% | 155.1 | CV 79.2, FLEURS 8.2 |
| ro | Romanian | 123.5 | 0.4% | 77.2 | 0.5% | 93.9 | VoxPopuli 59.9, CV 17.3, FLEURS 0 |
| bn | Bengali | 86.8 | 0.3% | 63.7 | 0.4% | 129.6 | CV 63.7, FLEURS 0 |
| uz | Uzbek | 96.2 | 0.3% | 61.3 | 0.4% | 124.0 | CV 61.3, FLEURS 0 |
| kmr | Kurmanji Kurdish | 67.2 | 0.2% | 55.0 | 0.3% | 94.0 | CV 55.0 |
| et | Estonian | 59.2 | 0.2% | 49.4 | 0.3% | 109.5 | CV 40.0, FLEURS 7.4, VoxPopuli 2.0 |
| zh-TW | Mandarin (Taiwan) | 63.4 | 0.2% | 49.2 | 0.3% | 87.1 | CV 49.2 |
| hy | Armenian | 52.9 | 0.2% | 42.4 | 0.3% | 90.5 | CV 32.7, FLEURS 9.6 |
| mn | Mongolian | 59.9 | 0.2% | 40.0 | 0.2% | 82.3 | CV 40.0, FLEURS 0 |
| sv | Swedish | 54.6 | 0.2% | 35.6 | 0.2% | 64.1 | CV 28.6, FLEURS 7.0 |
| fi | Finnish | 48.5 | 0.2% | 32.6 | 0.2% | 48.7 | VoxPopuli 16.3, FLEURS 8.9, CV 7.4 |
| zh | Mandarin (mainland) | 277.4 | 0.9% | 25.4 | 0.2% | 29.9 | CallHome 20.3, FLEURS 5.1, CV 0 |
| ky | Kyrgyz | 41.5 | 0.1% | 24.7 | 0.1% | 48.8 | CV 24.7, FLEURS 0 |
| tt | Tatar | 30.5 | 0.1% | 17.8 | 0.1% | 32.0 | CV 17.8 |
| sr | Serbian | 20.2 | < 0.1% | 15.3 | < 0.1% | 27.6 | FLEURS 9.3, CV 6.0 |
| vi | Vietnamese | 20.7 | < 0.1% | 15.0 | < 0.1% | 26.5 | FLEURS 7.9, CV 7.1 |
| el | Greek | 28.6 | < 0.1% | 14.0 | < 0.1% | 25.6 | CV 14.0, FLEURS 0 |
| ha | Hausa | 22.8 | < 0.1% | 13.7 | < 0.1% | 26.4 | FLEURS 9.5, CV 4.1 |
| bg | Bulgarian | 29.9 | 0.1% | 13.2 | < 0.1% | 26.4 | CV 13.2, FLEURS 0 |
| ko | Korean | 12.8 | < 0.1% | 8.2 | < 0.1% | 15.4 | FLEURS 6.1, CV 2.0 |
| hr | Croatian | 57.7 | 0.2% | 5.6 | < 0.1% | 11.5 | FLEURS 5.6, VoxPopuli 0 |
| hsb | Upper Sorbian | 4.0 | < 0.1% | 3.0 | < 0.1% | 6.6 | CV 3.0 |
| cv | Chuvash | 7.8 | < 0.1% | 2.7 | < 0.1% | 5.4 | CV 2.7 |
| gn | Guarani | 4.6 | < 0.1% | 2.5 | < 0.1% | 4.3 | CV 2.5 |
| kk | Kazakh | 19.6 | < 0.1% | 0.5 | < 0.1% | 0.9 | CV 0.5, FLEURS 0 |
| ab | Abkhaz | 201.4 | 0.7% | 0.0 | 0% | 0.0 | CV 0 |
| bs | Bosnian | 14.5 | < 0.1% | 0.0 | 0% | 0.0 | FLEURS 0 |

- CV is Common Voice. Its 53 locales give 52 languages here: `zh-HK` and `yue` are both Cantonese, and `zh-TW` is kept apart from mainland Mandarin.
- FLEURS adds Bosnian and Croatian, which Common Voice does not have; Bosnian fails the bar, and Croatian keeps only FLEURS.
- Mainland Mandarin keeps only CallHome and FLEURS (25.4 h), because Common Voice Mandarin fails the bar.

### Language families

Information only: there is no per-family headline, and there is no minimum share of non-Indo-European speech ([0018](../adr/0018-datasets.md#languages)).

| Family | Main sources |
| --- | --- |
| Indo-European | Common Voice (English, Catalan, German, Belarusian, French, Spanish, ...), MLS, VoxPopuli, SWC, FLEURS, LibriVAD, AMI, CallHome English, German and Spanish, Speech Commands, VOiCES |
| Atlantic–Congo | Common Voice Kinyarwanda, Luganda, Swahili; FLEURS Luganda, Swahili |
| Turkic | Common Voice Uyghur, Bashkir, Turkish, Uzbek, Kyrgyz, Tatar, Chuvash, Kazakh; FLEURS Kyrgyz, Turkish, Uzbek, Kazakh |
| Sino-Tibetan | Common Voice Mandarin and Cantonese, CallHome Mandarin, FLEURS |
| Afroasiatic | Common Voice Kabyle and Hausa; FLEURS Hausa |
| Basque | Common Voice |
| Japonic | Common Voice, CallHome, FLEURS |
| Kartvelian | Common Voice Georgian, FLEURS |
| Uralic | Common Voice and VoxPopuli Hungarian, Estonian, Finnish; FLEURS |
| Dravidian, Kra–Dai, NW Caucasian, Mongolic | Common Voice Tamil, Thai, Abkhaz, Mongolian; FLEURS Tamil, Thai, Mongolian |
| Austroasiatic | Common Voice and FLEURS Vietnamese |
| Koreanic | Common Voice and FLEURS Korean |
| Tupian | Common Voice Guarani |

- MLS, SWC, LibriVAD, AMI, Speech Commands and VOiCES are Indo-European (English, German, Dutch, French, Spanish, Italian, Portuguese, Polish).
- Families by current speakers ([Wikipedia, List of language families](https://en.wikipedia.org/wiki/List_of_language_families)): Indo-European (586 languages, 3.24 billion speakers), Sino-Tibetan (1.39 billion), Atlantic–Congo (500 million), Afroasiatic (499 million), Austronesian (326 million), Dravidian (253 million), Turkic (180 million), Japonic (129 million), Austroasiatic (116 million), Kra–Dai (82 million), Koreanic (77 million), Nilotic, Mande, Uralic (21 million), Mongolic, Quechuan; Basque is an isolate.

### Source types

| Type | Sources |
| --- | --- |
| Crowd-sourced read sentences | Common Voice, Speech Commands |
| Read audiobooks and Wikipedia | MLS, SWC, FLEURS, LibriVAD |
| Parliament, semi-spontaneous | VoxPopuli |
| Meetings and telephone conversations | AMI, CallHome |
| Re-recorded far-field read speech | VOiCES |

- Outside Europe, Common Voice is the only public source with many speakers and transcripts, so the non-Indo-European hours are almost all Common Voice, and language family and source type are confounded.
- Conversational and telephone speech is a small share of the pool (AMI and CallHome only), although the deployment target is telephone audio; the channel simulation of [0021](../adr/0021-telephone-channel-simulation.md) runs on augmented samples only, its mix includes a no-channel group, and it does not make them conversational.

## Common Voice

- Scripted Speech is distributed only through the Mozilla Data Collective (MDC) since October 2025. Release 27.0 has 295 locales, all CC0-1.0 and free, 0.94 TB together; 73 have at least 20 validated hours, 39 at least 100 h (from `cv-corpus-27.0-2026-09-11.json` in `common-voice/cv-dataset` at the pinned commit).
- The fetcher takes the 53 locales that have an MFA model (670 GB) and records the validated hours and speakers per locale in its manifest.
- Licence: CC0-1.0. The dataset terms add two forbidden uses: re-hosting or re-sharing the dataset, and any attempt to identify speakers. The MDC terms (updated 2026-10-28) grant rights only through that licence and forbid redistribution; they do not restrict machine-learning training or commercial use of the data, and "model outputs" must contain no personal data. Audio, also modified (mixed, noised, resampled), is never published, only code and our own labels.
- Download: after accepting each dataset's terms on the MDC site, the official API returns a short-lived URL, so the fetch is scripted.
- Validated clips: English 1,929,854 (2,723.8 h), German 953,365 (1,385.7 h), French 792,011 (1,095.3 h). Official splits (clips): English train 1,147,829, dev and test 16,403 each; German 624,800 and 16,209; French 621,982 and 16,207.
- The release statistics give 19,954 validated hours for the 53 locales, but as validated clips times the mean duration of all clips, so they are an estimate and not an upper bound: English 2,826.8 h against 2,723.8 h measured, Catalan 3,392.4 h against 3,465.7 h. Across the 53 locales the two agree within 0.1% (19,954 h and 19,965.0 h measured).
- The splits come from CorporaCreator: every speaker lands in exactly one split, each sentence is kept once, and the speakers with the fewest clips fill test, then dev, so every heavy speaker is in train.
- The trap in the official splits: because each sentence is kept once in train, for many languages the official train split is a small part of the validated clips: Japanese 24 h of 373 h, Persian 33 of 373, Russian 39 of 257, Pashto 252 of 3,530.
  A VAD does not need sentence-disjoint splits, only speaker-disjoint ones, so [0018](../adr/0018-datasets.md#splits) trains on every validated clip whose speaker is in neither the official dev nor test split.
  The fetcher's manifest records the resulting train pool and the hours left under the per-speaker cap.
- The official dev and test are per locale, so a speaker can be in the dev of one locale and in the test of another: the full index has 720 such speakers. [0018](../adr/0018-datasets.md#splits) accepts this limitation and says which overlaps are a problem. Train is speaker-disjoint from validation and test, because a speaker in the dev or test of any locale is never train. The official rows stay as published: the adapter counts these speakers in `report["dev_test_speaker_overlaps"]`, and `verify` reports an ID of two languages as one counted note per source (`same ID in two languages across validation and test: N`), not as a problem. A train speaker in validation or test, in any language, is a problem.
- `zh-HK` and `yue` are both `yue`, so 17 speakers are in two splits of one language and are re-split ([0018](../adr/0018-datasets.md#splits)). The adapter counts them in `report["yue_resplit_speakers"]`, which the index manifest records under `adapter`; `dev_test_speaker_overlaps` still counts the official rows.
- Speaker imbalance cannot be read from the release statistics; the manifest records the ten largest train speakers.
- Common Voice is its own device source, not clean speech: the clips carry device noise, reverberation and clicks, at an unknown baseline.
- Spontaneous Speech 5.0 (CC0-1.0, the same MDC terms) has one transcript per clip and no timestamps: English 18.6 h (8.4 h validated; train 5.0 h, dev 1.8 h, test 1.6 h), German 1.5 h and French 2.4 h without splits.
- Hours per locale, measured from the extracted TSVs by the rule of `split_stats` in `sources/commonvoice/fetch.py`. The train pool is every validated clip of a speaker in neither dev nor test of that locale (raw splits). The indexed hours of the build, where a speaker in the dev or test of any locale is not train, are in the [language table](#language-table).

  | Locale | Validated h | Train pool h | Pool speakers | Largest speaker h |
  | --- | --- | --- | --- | --- |
  | Catalan (`ca`) | 3,465.7 | 3,409.5 | 26,467 | 272.5 |
  | English (`en`) | 2,723.8 | 2,662.6 | 65,935 | 99.9 |
  | Kinyarwanda (`rw`) | 2,034.0 | 1,975.1 | 605 | 64.5 |
  | Belarusian (`be`) | 1,808.7 | 1,755.6 | 3,729 | 293.9 |
  | German (`de`) | 1,385.7 | 1,327.1 | 11,278 | 116.9 |
  | French (`fr`) | 1,095.3 | 1,042.1 | 11,764 | 56.8 |
  | Spanish (`es`) | 619.9 | 565.7 | 7,914 | 47.5 |
  | Kabyle (`kab`) | 568.0 | 523.2 | 337 | 62.7 |
  | Basque (`eu`) | 482.6 | 429.2 | 3,438 | 17.0 |
  | Luganda (`lg`) | 435.6 | 389.2 | 140 | 41.2 |
  | Uyghur (`ug`) | 460.5 | 369.9 | 182 | 43.1 |
  | Japanese (`ja`) | 386.7 | 347.1 | 3,487 | 12.3 |
  | Swahili (`sw`) | 407.5 | 330.3 | 153 | 42.6 |
  | Italian (`it`) | 357.8 | 304.5 | 1,444 | 11.4 |
  | Mandarin (`zh-CN`) | 254.1 | 215.2 | 2,031 | 1.6 |
  | Bashkir (`ba`) | 257.8 | 213.4 | 142 | 32.0 |
  | Russian (`ru`) | 254.4 | 203.4 | 624 | 13.4 |
  | Georgian (`ka`) | 251.0 | 193.2 | 1,292 | 68.6 |
  | Cantonese (`yue`) | 204.1 | 182.3 | 111 | 9.6 |
  | Tamil (`ta`) | 234.5 | 182.1 | 29 | 91.9 |
  | Abkhaz (`ab`) | 204.9 | 157.4 | 376 | 2.8 |
  | Portuguese (`pt`) | 184.1 | 133.7 | 567 | 15.8 |
  | Polish (`pl`) | 175.6 | 122.9 | 299 | 12.3 |
  | Thai (`th`) | 178.9 | 117.2 | 294 | 33.0 |
  | Hungarian (`hu`) | 136.1 | 96.0 | 133 | 21.1 |
  | Welsh (`cy`) | 120.9 | 89.9 | 505 | 5.2 |
  | Turkish (`tr`) | 129.2 | 86.5 | 57 | 23.6 |
  | Chinese, Hong Kong (`zh-HK`) | 109.0 | 82.2 | 728 | 5.5 |
  | Dutch (`nl`) | 125.8 | 75.6 | 79 | 17.9 |
  | Ukrainian (`uk`) | 108.4 | 69.1 | 74 | 9.3 |
  | Kurmanji Kurdish (`kmr`) | 77.5 | 62.4 | 60 | 8.5 |
  | Uzbek (`uz`) | 107.2 | 61.7 | 8 | 13.2 |
  | Chinese, Taiwan (`zh-TW`) | 75.9 | 59.8 | 242 | 2.2 |
  | Czech (`cs`) | 77.3 | 46.2 | 500 | 9.0 |
  | Mongolian (`mn`) | 47.5 | 39.6 | 63 | 2.9 |
  | Bengali (`bn`) | 74.7 | 39.5 | 1,443 | 1.4 |
  | Estonian (`et`) | 51.5 | 35.3 | 351 | 1.9 |
  | Swedish (`sv-SE`) | 46.7 | 31.3 | 28 | 13.1 |
  | Kyrgyz (`ky`) | 38.3 | 25.5 | 93 | 4.2 |
  | Tatar (`tt`) | 32.4 | 19.5 | 3 | 15.2 |
  | Armenian (`hy-AM`) | 39.4 | 17.9 | 16 | 2.4 |
  | Greek (`el`) | 20.2 | 14.2 | 20 | 4.3 |
  | Romanian (`ro`) | 25.0 | 12.7 | 25 | 2.5 |
  | Finnish (`fi`) | 15.7 | 9.3 | 10 | 4.5 |
  | Bulgarian (`bg`) | 17.5 | 7.3 | 3 | 3.2 |
  | Chuvash (`cv`) | 24.2 | 5.9 | 17 | 1.7 |
  | Vietnamese (`vi`) | 7.9 | 4.2 | 1 | 4.2 |
  | Serbian (`sr`) | 7.2 | 3.2 | 9 | 0.8 |
  | Hausa (`ha`) | 4.3 | 2.4 | 1 | 2.4 |
  | Guarani (`gn`) | 4.8 | 2.3 | 2 | 1.3 |
  | Upper Sorbian (`hsb`) | 4.0 | 1.5 | 1 | 1.5 |
  | Korean (`ko`) | 2.7 | 1.2 | 4 | 0.5 |
  | Kazakh (`kk`) | 2.5 | 0.9 | 6 | 0.2 |
  | **Total, 53 locales** | **19,965.0** | **18,155.0** | **147,120** | |

- Which model labels each language is in [`forced-alignment.md`](forced-alignment.md#which-aligner-for-which-language) and [0025](../adr/0025-alignment-labelling.md).

- Cantonese also has `zh-HK`, which the index maps to `yue` (`commonvoice.LANGUAGE`): 109.0 h validated, 82.2 h in the train pool of 728 speakers, the largest 5.5 h. So Cantonese has 313.1 h validated and 264.5 h in the train pool.

## Per-source facts

Pins, URLs and checksums are in the fetchers (`training/src/openvad_train/sources/<source>/fetch.py`); licences and fetch details are also in [`data/README.md`](../../../data/README.md).

### SWC

- Spoken Wikipedia Corpora 2.0, Hamburg FDR record 1875, CC BY-SA 4.0: 37.6 GB zip with English (16.2 GB), German (14.2 GB) and Dutch tars; one `audio.ogg` per article.
- Each article's audio keeps its Wikimedia Commons licence: English 1,174 of 1,314 articles CC BY-SA (171.9 h aligned words), 66 public domain or CC BY, 47 GFDL-only, 27 without a recognised licence; German 948 of 1,010 CC BY-SA (246.0 h), 46 public domain or CC BY, 4 GFDL-only, 12 unknown.
- Alignments are word timings (`<n start end>` in ms) from Sphinx-4; German acoustic models were bootstrapped from earlier models (Baumann 2010) and Voxforge, the English model's training data is not documented.
- Only aligned words are speech; a gap between two aligned words with no unaligned token between them is non-speech (about 32 h English, 46 h German); everything else is unknown, not non-speech.
- Aligned words sum to 516.9 h: English 184.1 h, German 254.2 h, Dutch 78.6 h (summing word timings per article).
- Reader names come from each article's `info.json`, with wiki-link forms and case merged by hand-written rules: 845 names over the 5,396 aligned articles, so the count depends on those rules; 151 articles (23.2 h) have no reader name. The index drops them (owner, 2026-11-18): they would bypass the speaker cap, and no split could be checked for them. It counts them in the manifest's `adapter.readerless` (`articles`, and `hours` of aligned speech as the gap rule leaves it, for the languages indexed), whatever their sample rate, so such an article is not also listed in `adapter.eight_khz`.
- The two largest readers are Blik (German, 76.4 h) and Jcb (Dutch, 66.1 h, 84% of the Dutch hours).
- Six of the 5,521 articles are exactly 8 kHz (Dutch `Kampvuur` and `Slag_om_Engeland`; English `Bob_Ferguson_(infielder)`, `Garfield_Minus_Garfield`, `Museum_of_Bad_Art` and `Tank`); 19 more are 8.8 or 11.025 kHz and are resampled by ffmpeg. The index leaves the 8 kHz parts out and records them in the manifest's `adapter.eight_khz`, because `decode_16k` does not call the OpenVAD resampler (ADR 0009) and refuses 8 kHz files (owner, 2026-11-13). Reader splits still count their hours.
- 21 reserved-talker files of one reader (`viktor o. ledenyov`; 20 on a whole-second 300 s grid, `Viktor_Bunyakovsky` 3,641 s) are padded with encoded digital silence after the real audio: `english/Economic_Club_of_New_York/audio.ogg` has a header and a full decode of 1,801.0 s and its last non-zero sample at 374.375 s, `english/Klaus_Schwab` 901.0 s and 216.98 s (read-only check). The index therefore sets `duration_s` to the end of the audio when a part's last 5 s are all zeros (`swc.audio_end`, soundfile reads of the tail only), and the header's length otherwise; reading `Economic_Club_of_New_York` with it gives 374.374 s in 0.36 s. Word times still run over the header lengths.
- The same padded tail exists outside SWC and is accepted (owner, 2026-11-14). MLS speaker 2959 (Portuguese, train) has about 11 of its 28 reserved clips with about 4.8 s of digital silence at the end (an estimate from a sample; `pt/2959_2564_000012`: header 19.03 s, audio to 14.27 s), and so does one Common Voice Catalan clip (`common_voice_ca_38198367`: header 9.0 s, audio to 6.6 s). Labels are unaffected, since talkers carry no labels. A babble or SSN span (at least 10 s) that is partly silent only shifts the target-to-interference ratio (TIR) of that row; a competing segment (from 200 ms) that lies wholly inside such a tail is a silent read like any digital silence. A talker span under -70 dBFS RMS, not only exact zeros, counts as silent too (owner, 2026-11-24). A silent talker read falls back to its planned spare reads, and only a read whose spares are all silent fails its row (owner, 2026-12-01; [dataset construction spec](../spec/dataset-construction.md)). Only SWC gets the end-of-audio `duration_s`. No other source reserves talkers (FLEURS draws Common Voice talkers).
- A reader over the speaker cap goes to train, and the split is by reader and aligned hours.

### MLS

- OpenSLR 94, CC BY 4.0, read LibriVox audiobooks in 8 languages, 16 kHz (downsampled from 48 kHz).
- Train hours and speakers (raw splits): English 44,659.7 h, 5,490; German 1,966.5 h, 176; Dutch 1,554.2 h, 40; French 1,076.6 h, 142; Spanish 917.7 h, 86; Italian 247.4 h, 65; Portuguese 161.0 h, 42; Polish 103.7 h, 11. Dev and test are about 2 to 16 h each per language, with 2 to 21 speakers per gender.
- Train hours and speakers in our splits (raw splits in brackets): German 1,894.2 h, 172 (1,966.5 h, 176); Dutch 1,554.2 h, 40 (1,554.2 h, 40); French 1,071.6 h, 134 (1,076.6 h, 142); Spanish 917.7 h, 85 (917.7 h, 86); Italian 245.6 h, 63 (247.4 h, 65); Portuguese 142.7 h, 41 (161.0 h, 42); Polish 103.6 h, 11 (103.7 h, 11). The rounded rows sum to 5,929.6 h against 5,929.7 h unrounded; the speakers, summed over the languages, are 546 with 506 distinct ids.
- Splits are speaker-disjoint, and each chapter appears in one split only. The English train set shares speakers and books with LibriSpeech train; its dev and test sets are independent of LibriSpeech's.
- Segments are 10 to 20 s, cut at silences found by an acoustic model; transcripts were matched from the book texts, no alignments are shipped.
- Archives (FLAC / Opus): English 2.4 TiB / 651 GiB, German 115 / 29 GiB (German FLAC measured: 123 GB), Dutch 86 / 23 GiB, French 61 / 16 GiB, Spanish 50 / 14 GiB, Italian 15 / 3.8 GiB, Portuguese 9.3 / 2.5 GiB, Polish 6.2 / 1.6 GiB. The Opus set averages about 35 kbit/s (651 GiB over the English hours). Extracted (each archive is deleted after extraction), the seven languages take 377.2 GB in 1,473,361 files (`mls/manifest.json` on the share, the sum of file sizes).

### VoxPopuli

- `facebookresearch/voxpopuli`: European Parliament plenary speech, semi-spontaneous, 16 kHz mono Ogg Vorbis segments cut from whole sessions.
- Licence: data CC0 (the raw audio also falls under the European Parliament's legal notice). The README puts the code under CC BY-NC 4.0 while the source headers say MIT; the code is not vendored, and the little we need (download the session tars, read the annotation table, cut segments) is reimplemented.
- Transcribed part: 16 languages; the fetcher takes 13. Left out: Slovak (35 h), Slovene (10 h) and Lithuanian (2 h).
- Transcribed part (the paper's figures): 1,791 h in 16 languages, for example English 543 h and 1,313 speakers, German 282 h and 531, French 211 h and 534, Spanish 166 h and 305, Polish 111 h and 282, Italian 91 h and 306, Dutch 53 h and 221. The annotation tables give somewhat different hours without the `invalid` rows (French 222.8 h, English 546.5 h).
- The annotation table (`annotations/asr/asr_<lang>.tsv.gz`) gives session, speaker ID, start and end, original and normalised text, a decoded hypothesis with CER and WER, VAD intervals and a split (`train`, `dev`, `test`, `invalid`). `invalid` rows are segments whose text does not match the audio (English 724.7 h, German 201.3 h).
- A clip starts exactly at the upstream VAD onset: the first `vad` interval equals `start_time` in 100% of the rows of the raw tables, so a clip has no leading silence and MFA puts its first word at 0 ms. The `align` drop rules therefore exempt VoxPopuli from the first-20-ms rule ([0025](../adr/0025-alignment-labelling.md), owner, 2026-11-13).
- The official splits are not speaker-disjoint: English test shares 109 of its 286 speakers with train, German 72 of 123, French 77 of 144, Spanish 55 of 96.
- The source audio of the transcribed part is one set of 12 yearly tars (`audios/original_2009.tar` to `original_2020.tar`), 77.3 GB for all 16 languages.
- The 384k h unlabelled set has no labels.

### AMI

- CC BY 4.0 (Edinburgh); the OpenSLR 16 page states CC BY-NC-SA 2.0, and the stricter one is kept (owner, 2026-11-10). 100 h of English meetings, 171 meetings, spontaneous speech with overlap; individual headset (IHM), headset mix and distant microphone arrays, 16 kHz.
- Manual transcripts with word timings (`ami_public_manual_1.6.2.zip`, 22.9 MB).
- The full-corpus-ASR partition is speaker-disjoint (checked against `corpusResources/meetings.xml`): train 136 meetings, 152 speakers, 80.6 h; dev 18 meetings, 21 speakers, 9.7 h; test 16 meetings, 16 speakers, 9.1 h.
- Meetings with five participants also have `Headset-4`.
- Each audio stream is about 11.5 GB for the whole corpus (16 kHz, 16-bit, measured on `ES2002a`); IHM has one stream per participant, about 46 GB for four.
- In an IHM channel the wearer is the dominant speaker and the others are crosstalk.
- The adapter (`sources/ami/adapter.py`, measured on the share) gives 678 headset clips of 189 participants: train 543 clips and 323.1 h, dev 72 and 38.7 h, test 63 and 35.4 h; the words of a wearer's `words.xml` are 93.1 h of speech. Of 1,147,783 `<w>` elements 4 have no times and 11 end before they start; they are dropped. Vocal sounds, disfluency markers and gaps are other elements.
- Cut by `split_over` the 397 h become 61,562 samples with median 24.8 s in the published dataset. A sample is never cut inside speech, so 104 of them (0.17%) pass 30 s, at most 40.2 s, where a word crosses the limit or a last piece under 1 s joins the one before. A new plan cuts four clips differently: 61,564 samples, 102 of them over 30 s, at most 34.3 s, three samples get new IDs, two of them in the test split (`ES2004c.Headset-2`), and four, one of them in the test split, keep their ID, which names only the start, and end earlier. 13,510 samples (94.3 h of the 397.2 h) hold no speech, because a participant is quiet for long stretches; they are kept as non-speech examples, and capping them is an owner decision.
- Every AMI headset WAV is far above `_LONG_FILE_S` (60 s), so a first read of one also pays the whole-file integrity decode of `decode_16k` once per process, as VoxPopuli does (see "Reading as-is audio over the share").

### CallHome

- TalkBank mirror on Hugging Face (`talkbank/callhome`, gated), CC BY-NC-SA 4.0; TalkBank itself is CC BY-NC-SA 3.0 and excludes commercial AI products. The paid Linguistic Data Consortium edition is LDC2026S06.
- Calls (from the dataset card; hours measured to the last turn end): English 140 calls, 20.3 h; German 120, 18.4 h; Japanese 120, 18.7 h; Spanish 140, 21.9 h; Mandarin 140, 20.3 h; 660 calls, 99.6 h, 11.2 GB of parquet. The union of the turns is 89.2 h of speech; the calls carry 1,556 speaker labels.
- The audio is mono 16-bit WAV at 16 kHz, cut to the transcribed span of each call (all but the 16 calls of the deny-list below). The original calls are 8 kHz telephone recordings; the mirror documents neither the upsampling nor the mix of the two sides into one channel. The files are used unchanged, with `band = narrow_native`, so no train-time narrowband step is applied ([0021](../adr/0021-telephone-channel-simulation.md)).
- Labels: start and end time and speaker letter (`A`, `B`, sometimes `A1`, `B1`, `B2`) per turn; no transcripts and no speaker IDs across calls. Turns of the two sides overlap, and pauses inside a turn count as speech.
- A shard has no call IDs and no audio path, only the row; a call is `<language>/<shard stem>/<row>`. On the 644 calls that hold speech the last turn ends where the audio ends (within the 0.1 s of the measurement, and to the sample on the 6 calls whose margin was a tenth of a second short), so the clip is as long as its last turn.
- 16 Spanish calls hold no speech and are left out by a deny-list in the adapter (`NOT_SPEECH`, owner, 2026-11-14). Their audio is band-limited constant noise at about -13 dBFS: the 10 ms RMS range (5th to 95th percentile) is at most 5.2 dB, against at least 24.3 dB in every other call of the 660. Ten of them are also shorter than their transcript (278 to 444 s of audio against 603 to 649 s up to the last turn), so their turns point past the end of the audio. They are `spa/data-00000-of-00005` rows 1, 2, 8, 14, 17, 22 and 27, `data-00001` rows 0, 2 and 23, `data-00002` rows 11 and 16, `data-00003` rows 6 and 9, and `data-00004` rows 18 and 27. The splits are made over all 660 calls and the 16 are removed afterwards, so no other call changes split: 15 of them were train and 1 was validation. Calls and last-turn hours after the deny-list: 513 train (77.4 h), 65 validation (10.0 h), 66 test (9.5 h). The adapter lists them in its report under `not_speech` (call ID, split, last-turn seconds), so the index manifest does too.
- The adapter (`sources/callhome/adapter.py`, measured on the share with its own code after the deny-list) splits the 660 calls by the rank of their ID and keeps 644: 513 train (77.4 h), 65 validation (10.0 h), 66 test (9.5 h). The speech union is 86.6 h: 69.2 h train, 9.0 h validation and 8.4 h test. The ±0.25 s around every turn boundary masks 33.0 h of the 97.0 h (the union of the intervals, which overlap because turns are dense); outside the mask 60.3 h of speech remain, 48.0 h of them in train. Cut by `split_over` the calls become 15,662 samples (12,499 in train) with median 22.4 s, of which 284 (1.81%) pass 30 s (at most 132.4 s) because overlapping turns leave no gap to cut at. The speaker labels are the distinct sides per call: 1,513 (1,220 in train, 150 in validation, 143 in test).
- Reading one row means decoding the call out of its Parquet row group: about 6 s each for 300 to 600 s calls on the M3 Pro over SMB.

### FLEURS

- Hugging Face `google/fleurs`, CC BY 4.0, not gated: read Wikipedia sentences (FLoRes) in 102 languages, 16 kHz WAV.
- The 42 fetched languages hold 397.6 h of train, 49.3 h of dev and 115.8 h of test, 129.4 GB on disk: 13.4 h per language on average, and from 5.1 h (Georgian) to 13.6 h (Hausa) of train.
- Examples: German train 9.0 h, dev 1.3 h, test 3.2 h; English 7.5, 1.1 and 1.8 h. Per language about 2.4 GB, of which the test archive is about 0.6 GB; about 248 GB for all languages.
- Train is speaker-disjoint from dev and test according to the FLEURS paper; the TSVs carry gender but no speaker IDs, so this cannot be checked.

### Speech Commands

- v0.02 (CC BY 4.0): 105,829 one-second words of 35 keywords from 2,618 speakers; the official `validation_list.txt` and `testing_list.txt` split by speaker hash. Labels are per clip only.
- The index (`speech-commands.manifest.json`) has 105,835 clips: the 105,829 words plus the 6 `_background_noise_` recordings (399.4 s, 60 to 95 s each, train, no speaker). Train is 84,849 clips and 23.2 h, 84,843 of them words (23.1 h); validation 9,981 clips (2.7 h), test 11,005 (3.0 h).

### VOiCES

- CC BY 4.0, no credentials needed, S3 bucket `lab41openaudiocorpus`.
- Devkit 27.5 GiB (29.5 GB), a subset of the release (recorded as 417.5 GiB and as 448.8 GB, which is 418.0 GiB).
- The release re-records 3,903 utterances (≈ 15 h) 256 times, the devkit 600 of them 32 times.
- The devkit holds 83.9 h of re-recordings (19,200 files, each of the 600 source recordings 32 times; the 600 sources are 2.62 h) plus 234.7 h of distractor-only room noise (256 files). Measured from the WAV headers and file sizes of the devkit on the share (16 kHz, 16-bit mono).
- Its speech is re-recorded LibriSpeech "clean". Of its 300 speakers, 12 are from `dev-clean`, 64 from `train-clean-100`, 224 from `train-clean-360` and none from `test-clean` (checked 2026-11-03).
- The devkit ships the 600 source recordings (`source-16k/{train,test}/sp<speaker>/Lab41-SRI-VOiCES-src-*.wav`), 16 kHz and as long as their re-recordings, so the delay is measured on the files and no speaker is left uncovered. `references/{train,test}_index.csv` list the 19,200 re-recordings (12,800 and 6,400); `references/time_values.csv` is the release's table of lags for all 998,400 files, with the opposite sign to ours. The lag measured by cross-correlation agreed with it to the sample on 30 of 30 random devkit recordings (up to 972 samples, 61 ms). The search window is ±0.5 s, because 954 of the 18,432 recordings lag by 0.25 to 0.5 s (a window of ±0.25 s put the peak at an arbitrary lag for them, and for 2 near 7.9 s).
- The adapter (`sources/voices/adapter.py`, measured on the share) gives 18,401 clips: train 15,526, validation 1,405, test 1,470. Of the 19,200 recordings, 768 of the 12 `dev-clean` speakers are dropped, and 31 more because the measured lag differs from the devkit table by over 16 samples (`delay_disagrees_with_devkit`; none is missing from the table, `no_devkit_delay` is 0); 952 kept recordings lag by 0.25 to 0.5 s. The clips have 288 speakers: 243 train (the 64 `train-clean-100` speakers and 179 of the 224 others), 22 validation and 23 test. Measuring all delays took 549 s for 18,432 recordings (each recording and, once per 32, its source are read); `index` measures them in `clips` and reuses them in the same run, `plan` measures again for the clips that remain.

### Noise: DEMAND, MUSAN, WHAM!

- DEMAND (Zenodo 1227121): 18 environments of 16 channels each. 17 exist at 16 kHz. SCAFE exists only at 48 kHz: `fetch demand` downloads its 48 kHz zip and downsamples every channel to 16 kHz with ffmpeg (ADR 0009), and the manifest's `resampled` records the zip, the ffmpeg and libswresample versions and the arguments, so Street has three scenes (SPSQUARE, STRAFFIC, SCAFE) like LibriVAD. The record metadata says CC BY 4.0, its description CC BY-SA 3.0; the stricter one is recorded.
  - The nine noise categories take DEMAND scenes by first letter (D, N, O, P, S, T) for Domestic, Nature, Office, Public, Street and Transport. The 16 channels of a scene are one recording of 300 s, so the split is by scene and all 16 channels go with it (owner, 2026-11-18); a draw takes the scene of the sample's split and a random channel of it. Train / validation / test: Domestic DWASHING / DKITCHEN / DLIVING; Nature NFIELD / NPARK / NRIVER; Office OHALLWAY / OOFFICE / OMEETING; Public PCAFETER / PRESTO / PSTATION; Street SPSQUARE / STRAFFIC / SCAFE; Transport TCAR / TBUS / TMETRO ([spec](../spec/dataset-construction.md#acoustic-mix-augmented-sources)).
  - Limits: MUSAN's 9.7 minutes are shared by all splits (seen noise; MUSAN's share of a category's noise draws is Nature 46.8%, Street 29.5%, Transport 21.5%, Public 20.4%, Domestic 9.8% and Office 0%, about 21% of the draws of the six DEMAND categories in every split (owner, 2026-11-20)); LibriVAD `medium` train holds channels 1 to 12 of every scene, so the drawn DEMAND noise of Test-broad is seen noise for a model trained on all of it, as in Big (Small and Medium train on a part of it whose scene coverage is not measured); the LibriVAD part of Test-broad takes its noise from channels 15 and 16 of every scene (validation 13 and 14) ([0020](../adr/0020-evaluation-benchmarks.md), "Noise in the test audio"); Picovoice mixes 10 scenes, of which DWASHING, NFIELD, OHALLWAY and TCAR train.
- MUSAN (OpenSLR 17, every subfolder LICENSE read): no NC files.
  - 1,970 of 2,016 files are public domain, CC BY or CC BY-SA (music 40.1 h, noise 6.2 h, speech 60.5 h; 12.6 GB with the unused speech and music). Their music is 20.8 h public domain or CC BY and 19.3 h CC BY-SA; 12.8 h of it has vocals.
  - The other 46 are music files (2.5 h): 32 CC BY-ND 3.0 and 14 with no licence statement (8 in `fma-western-art`, 6 in `jamendo`, 2 of them absent from the LICENSE file).
- MUSAN speech: LibriVox readings tagged per file in 15 languages (English 76 files, German 16, Spanish 11, French 11, Russian 9, Portuguese 9, Dutch 9, Italian 8, Chinese 7, Hebrew 4, Tagalog 3, Japanese 3, Polish 2, Latin 1, Hungarian 1); no word labels, and not used: MUSAN contributes noise only, and its music is not used either ([spec](../spec/dataset-construction.md#acoustic-mix-augmented-sources)). Its 6.2 h of noise are sorted into the nine noise categories by keyword.
- WHAM! noise (`wham_noise.zip`, CC BY-NC 4.0 on the official page `wham.whisper.ai`):
  - Noise only, no WSJ0 mixtures. Recorded in late 2018 in restaurants, cafes, bars and parks in the San Francisco Bay Area with a binaural microphone pair; segments with intelligible speech were removed.
  - 32-bit float WAV, 2 channels, 16 kHz. Splits (from the zip directory, 128,000 bytes per second): `tr` 20,000 files, 58.0 h; `cv` 5,000 files, 14.7 h; `tt` 3,000 files, 9.0 h; 81.7 h in total, 37.6 GB unpacked.
  - `metadata/noise_meta_*.csv` give the recording, location and day of each clip. The splits share no recording and no location (`tr` 25 locations, `cv` 11, `tt` 8), so `cv` and `tt` are unseen locations for a model trained on `tr`.
  - LibriVAD's City noise is cut from WHAM! by split (`Scripts/create_city_noise.py`): 3 h of `tr` for its train, 30 min of `cv` for validation, 30 min of `tt` for test.
  - OpenVAD's City category takes one random WHAM! channel per draw, `tr` for train and `cv` for validation, and (proposed, as in LibriVAD) `tt` for test; `tt` never trains.
- Distinct ambient noise for training is 58.7 h: 0.50 h from DEMAND, 0.16 h from MUSAN and 58.04 h from WHAM! `tr`. DEMAND's 288 WAV files (18 scenes of 16 channels) are 24.00 h in total, but the 16 channels of a scene record the same 300 s, so a scene holds 300.004 s of distinct audio (measured from the WAV headers on the share) and the 6 train scenes 0.50 h (30 minutes). Only the 9.7 minutes of MUSAN noise that the category table uses are drawn, not its 6.2 h.

### LibriSpeech and LibriVAD

- LibriSpeech `train-clean-100`, `dev-clean` and `test-clean` (7.3 GB) feed LibriVAD and Picovoice only. LibriVAD's speech is `train-clean-100`; its noise comes from DEMAND, WHAM! `tr` and its own babble and speech-shaped noise, and includes WHAM! (CC BY-NC 4.0).
- `medium` takes every 10th utterance of `train-clean-100` and mixes each one 54 times, so its 546 h NonConcat and 680 h Concat hold 10.1 h of unique utterances (2,854, by the index), not the 101 h of `train-clean-100`; each utterance appears 54 times by design.
- Splits: `medium` train is used as generated. `medium` test (from `test-clean`) is used as generated, in the test split and as the benchmark of [0020](../adr/0020-evaluation-benchmarks.md).
- `medium` val (from `dev-clean`) does not exist at the pinned revision, because `create_LibriSpeech_wav.py` converts only two splits; `just fetch librivad-val` generates it into `datasets/raw/librivad-val/` with its own manifest, because `create_LibriVAD.py` and `create_LibriSpeechConcat.py` already handle `val`, and `Files/Noises/*_val.wav` and the `dev-clean` alignments exist. It holds 14,634 NonConcat clips (27.4 h in the index) and 7,344 Concat clips, 8.6 GB with the labels (8,594,762,330 bytes in its manifest), validation only ([0024](../adr/0024-training-data-licence-policy.md)). The index keeps 6,912 of the Concat clips (33.3 h) after 432 label drops.
- Labels (`Files/Labels/<dataset>/<split>/<speaker>/<chapter>/<stem>.npy`) are one `int16` per sample, 1 speech and 0 non-speech. The 54 mixtures of an utterance share one label, which is as long as the wav for most (checked on 4 mixtures) but not for all. 38 plain `LibriSpeech` utterances (1,836 train, 108 validation and 108 test mixtures, 2 utterances each of `dev-clean` and `test-clean`) have a wav exactly one sample longer than the label: the same signal, so the adapter keeps them and repeats the last label value once (`label_one_sample_short` in the index manifest). Every other difference is dropped and counted (`label_length_mismatch`): 4,266 mixtures of `LibriSpeechConcat` (3,456 train, 432 validation, 378 test, 4.7% of the concatenated mixtures), among them the pairs of two chapters or speakers and some of one chapter. A concatenated pair `A_+_B` has its label in the folder of `B`, not of `A` (`1995-1836-0014_+_1837-0000` is under `1995/1837`, `1580-141084-0050_+_1995-1826-0000` under `1995/1826`), so upstream `match_labels.py`, which reads the folders from the first part, is wrong for pairs of different chapters or speakers; the adapter derives the folder from `B`, and all 252,396 mixtures of the medium train and test find a label file that way.
- The adapter (`sources/librivad/adapter.py`, measured on the share) gives 270,108 clips of 331 speakers: train 227,718 (251 speakers, 1,194.3 h), validation 21,546 (40, 60.7 h) and test 20,844 (40, 64.5 h), after dropping 4,266 mixtures as `label_length_mismatch` (train 3,456, validation 432, test 378; 274,374 before the drop). The one-sample cases are kept (`label_one_sample_short`: train 1,836, validation 108, test 108). The validation layout is read from `datasets/raw/librivad-val/{generated,labels}`. Reading the 252,396 wav headers took 42 min while another job read the share (one 4 KB read each, 14 ms).
- The label tree holds a file for every utterance of a split (2,620 for `test-clean`), not only for the medium subset, so listing it does not give the clips; the adapter lists the wavs.
- A LibriVAD-like set could be rebuilt by our own code from DEMAND, WHAM! and babble from our own speech sources, without LibriVAD's scripts and `Noises.zip`.

### Room impulse responses

- BUT ReverbDB, release 19_06, `RIR-Only` archive: CC BY 4.0 (project page; the `read_me.txt` of the release says Apache-2.0, and the stricter reading is kept, owner, 2026-11-10), 9,308,593,693 bytes. It holds 2,325 RIRs in 9 rooms (checked on the archive), measured with 31 microphones at about 5 speaker positions each; the RIRs are 16 kHz mono wavs under `PLACE/MIC_SETUP/SPK_SETUP/MIC_ID/RIR/` and are compensated for the delay between loudspeaker and microphone. Most of the archive is 60 s room-noise recordings, which the fetcher does not keep.
- OpenSLR 28 (RIRS_NOISES): Apache-2.0 (OpenSLR page), though OpenSLR 13 lists the RWCP database as "research and development use only", which is the stricter term and is kept (owner, 2026-11-10); 1,311,166,223 bytes, MD5 `e6f48e257286e05de56413b4779d8ffb`. Its `real_rirs_isotropic_noises` holds 325 RIRs from the AIR, REVERB 2014 and RWCP databases, with no room column: the committed table `sources/rirs/openslr28_rooms.tsv` maps the file names to 16 physical rooms, from the AIR 1.4 `load_air.m` room list, the RWCP micarray index and the LREC 2000 paper (one variable-reverberation room, so E1A to E1C and E2A, E2B are one id). The archive's own `rir_list` gives a Kaldi room-id that splits those, so it is not used. REVERB 2014 is one id. RWCP `type4` (38 files, left and right channels at angles) is in no index we found, so it has an id of its own. 287 of the 325 files have 2 to 30 channels (microphone arrays); the first channel is used. The simulated RIRs of the same archive (60,000) are not used, since the point of the room step is real rooms.
- Neither publisher gives a checksum, so the pinned SHA-256 (taken from a download whose gzip stream and zip index were read to the end) only detects a later change of the file. Run over all 2,650 RIRs, `apply_rir` found a direct path in every one. The room split of the 25 rooms is 21 train, 2 validation (`rvb2014`, `Hotel_SkalskyDvur_Room112`) and 2 test (`VUT_FIT_L207`, `rwcp-type4`); two is the smallest number the rule `round(rooms / 10)` gives, and one of the validation and test rooms has only 36 and 38 RIRs. `Hotel_SkalskyDvur_ConferenceRoom2` has unreliable measured microphone positions according to the release notes; its RIRs are used, since only the positions are in doubt.
- Both are used for the room step of [0021](../adr/0021-telephone-channel-simulation.md) (p = 0.5). The 25 rooms are ranked by a hash of the room name: the first tenth is validation, the next tenth test and the rest train, whatever slice or language is built. A draw picks a room of the split and then one of its RIRs, so a room with many measurements does not dominate. Each response is cut at its peak and scaled to unit energy, so it adds no label shift and keeps the mean power. `just fetch rirs` fetches both and puts 2,650 RIRs on the share (BUT ReverbDB 2,325 in 74.5 MB, OpenSLR 28 325 in 134.0 MB), 2,652 files and 208.8 MB with `index.tsv` and the OpenSLR 28 `README`, in the 25 rooms of `index.tsv`.

### AVA-Speech and Picovoice

- AVA-Speech: film audio in many languages; 151 of the 160 labelled videos are on the S3 mirror; the other 9 are listed in `missing.txt` and skipped.
- Picovoice voice-activity-benchmark (Apache-2.0, 2.3 GB) mixes LibriSpeech `test-clean` with 10 DEMAND environments at 0 dB. Four of them (DWASHING, NFIELD, OHALLWAY, TCAR) are train scenes, so the benchmark is partly seen noise; for a model trained on all of LibriVAD `medium` train, as in Big, which holds channels 1 to 12 of every scene, all ten are seen (the scene coverage of the part in Small and Medium is not measured).

### Fearless Steps

- Challenge Phase 4: CC BY 4.0 for the 100 h 8 kHz challenge corpus, its metadata and scripts by CRSS-UTDallas; the audio is English from the Apollo missions and itself falls under the NASA media usage guidelines.
- Access needs registration and acceptance of the challenge terms.
- Speech activity labels are human, as start and end times, scored with a collar (0.5 s in Phase 1 and 2, 0.25 s in Phase 3).

### Simsamu

- Hugging Face `medkit/simsamu`, MIT for the whole repository, audio and annotations. 61 simulated French emergency calls by 14 intern speakers, 3.22 h annotated, 2.61 h speech; mono AAC at 8 kHz, about 38 kbit/s (the README says 128 kbit/s).
- The caller's voice runs through the telephone network and a phone loudspeaker into the microphone; the regulator speaks into the microphone directly, so only the caller side is a telephone channel.
- The RTTM segments are speaker turns (one per SRT subtitle), so pauses inside a turn count as speech, as in CallHome; they never overlap. The gaps between turns have a median of 0.56 s, 31% are under 0.25 s. The word times in the JSON files look evenly spread, not aligned, and are not used.
- The README does not say whether the speakers consented to publication.

## Constructed audio: size and speed

Measured on a slice run (`openvad-slice`: 500 SWC German samples planned, 498 built, 2.09 h), on the macOS M3 Pro (6 performance and 6 efficiency cores) reading the share over SMB, ffmpeg 8.1.3, with the construct and codec code of commit `59515d6`.
These numbers size shards and plan runs; they are not the headline real-time factor, which comes from the reference CPU.

- Size: 135.1 MB of uncompressed tars for 2.086 h, which is 64.8 MB per hour (64.6 MB per hour of FLAC members).
  Per shard: train 64.9, validation 65.0, test 63.4 MB per hour. Half the samples go through G.722 and 84% have DEMAND noise, which is why this is above a clean-speech FLAC figure.
  `flac_mb_per_hour` in `BuildConfig` is set to 64.8.
- Speed: 7 min 8 s wall for the three shards (so three of the 11 workers ran), 617 s user plus 636 s system time, 2.5 CPU seconds per sample: **0.40 samples per second per core**.
  Seen per worker, the train shard built 398 samples in 428 s (0.93 samples per second per worker, each worker using about two cores with its ffmpeg and SMB reads).
- Integrity decode: every source file over 60 s is decoded once per process by `_verify_intact` before it is read. The slice's 316 distinct source files hold 162 h of Ogg (5.6 GB), and decoding all of them took 382 s on a cold cache, 1.21 s per file or about 1,500 times real time.
  That is about 30% of the construct CPU time at this scale. At full scale it is one decode per long file per worker, so a file that several workers read is decoded several times.
- Short MLS FLAC and FLEURS WAV files (16 kHz mono, 16-bit FLAC or float WAV, up to 60 s) are read in process with soundfile, not through an ffmpeg decode. libFLAC checks the CRC of every frame, and a file soundfile rejects or reads short still goes to the ffmpeg route, which judges it. Bytes after the last FLAC frame are ignored, not dropped as on the ffmpeg route (`invalid sync code`) (owner, 2026-11-11).
- One SWC Ogg (`german/Nike_des_Paionios/audio.ogg`) fails the integrity decode with a CRC mismatch; its two sampled chunks were left out and logged, as designed.

## Reading as-is audio over the share

Measured on the macOS M3 Pro (12 cores), Python 3.12.15, reading the share over SMB (`/Volumes/datasets/openvad`) through `load_audio`, one process and one read at a time, nothing copied. Rows are random with seed 0, built with `draw_sample` from the adapters' clips, so a row is a whole clip. These are the cold reads a training worker makes on first touch, not the headline real-time factor.

| Source | Reads | Distinct files | Reads per second | Median, 95th percentile, maximum |
| --- | --- | --- | --- | --- |
| Speech Commands (1 s WAV) | 1,000 | 1,000 | 6.06 | 143 ms, 280 ms, 674 ms |
| VoxPopuli (median 9.2 s of a session Ogg), integrity decode on first read | 691 of 1,000 (stopped at the 25 min budget) | 578 | 0.46 | 1.56 s, 7.8 s, 12.9 s |
| VoxPopuli, `_verify_intact` replaced by a no-op (seek only), 200 rows with seed 1 | 200 | 184 | 3.52 | 265 ms, 541 ms, 721 ms |

- A Speech Commands read spawns one ffmpeg per clip (`decode_16k` decodes a file of up to 60 s whole).
- A VoxPopuli session file is hours long, so `decode_16k` first decodes all of it once per process (`_verify_intact`, 4096 paths cached) and then seeks with soundfile. That first decode is what the first row costs: 0.46 reads per second against 3.52 with it off, about 7.5 times (two different random samples). A training worker pays it once per session file it touches, so with several workers the same file is decoded several times, and the 598,179 clips lie in 4,611 session files.
- Seeking alone is fast enough (about 0.27 s per row), so the open question for training is the integrity decode, not the seeks. Doing it once in `verify`, or caching the result on the share, would remove it from the reads; neither is built, and no audio is copied (owner's decision).
- A CallHome read decodes the whole call out of its Parquet row group, about 6 s for a 300 to 600 s call (3 calls timed), and a 30 s sample of it repeats that. Training on CallHome as it is needs the calls cached locally, which the owner has to decide.

## Scale references

- Granary v2 labels 463,062 h of speech, about 165,300 h of it flagged high quality, mostly unlabelled VoxPopuli (380,711 h) and LibriLight (49,334 h), with Whisper-style pseudo-transcripts and no word timings.
- LibriLight, which Granary draws on: audio from LibriVox, public domain; code MIT.
- An ASR corpus needs that volume for transcription; a VAD with a size budget of about 1 MB needs frame labels and diversity more than volume.
- Granary's high-quality pool would only matter as a filter or transcript source for unlabelled audio.
- Other corpora seen in Granary: People's Speech `clean` (EN), Europarl-ASR (EN, 1,023 h), VCTK (EN), FalAR (PT, 4,715 h, CC BY 4.0), Golos and Dusha (RU, custom licences), National Speech Corpus (Singapore EN).

### Candidates not fetched

Named in the repository, never fetched; hours are upstream claims or not measured.

| Candidate | Kind | Languages | Hours |
| --- | --- | --- | --- |
| LibriVAD `large` | LibriVAD's largest build | en | not measured |
| MLS English | read audiobooks; its train shares speakers with LibriSpeech train | en | not measured |
| Buckeye | spontaneous conversational interviews (non-commercial) | en | not measured |
| ESC-50, LibriMix noise, AudioSet | environmental noise and in-the-wild audio; AudioSet decays as videos disappear | | not measured |
| Europarl-ASR | parliament speech | en | 1,023 h (upstream) |
| FalAR | | pt | 4,715 h (upstream) |
| Golos, Dusha | custom licences | ru | not measured |
| People's Speech `clean`, VCTK, National Speech Corpus | | en (NSC: Singapore English) | not measured |
| LibriLight, unlabelled VoxPopuli | unlabelled audio without word timings, as used in Granary | en; 23 European languages | 49,334 h and 380,711 h (Granary) |

## Deferred

- `musan`, `alignments` and `wham` delete their archive before `write_manifest`, and none has a marker that says the fetch is done (wham's marker only skips the unpacking and its zip is still read for the listing). A crash in between leaves no manifest, and the next run downloads the archive again.

## Sources

- Common Voice 27.0 statistics: `common-voice/cv-dataset`, `datasets/scripted-speech/cv-corpus-27.0-2026-09-11.json`, commit `65ca2460d5e686ea03902a932bbca09b322dc4b0`.
- Granary v2: <https://huggingface.co/datasets/nvidia/Granary-v2>.
- Language families: <https://en.wikipedia.org/wiki/List_of_language_families>.
- MFA models: <https://github.com/MontrealCorpusTools/mfa-models/releases>.
- FLEURS: <https://huggingface.co/datasets/google/fleurs>.
