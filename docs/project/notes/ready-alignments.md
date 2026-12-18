# Ready-made alignments for the OpenVAD corpora

State of 2026-11-20.
Question: do word- or phone-level time alignments already exist for Common Voice 27.0, FLEURS, VoxPopuli (transcribed part) and Multilingual LibriSpeech (MLS) in the languages that still need a source of timings, so that we could use them instead of aligning?
Licence was not a criterion; it is recorded anyway.
It is a survey of what exists and how well it fits our clips, not an alignment run.
Everything below was read on the source page, the dataset card or the files themselves unless it says "not verified".
Figures that no source publishes and that I computed in this session are marked "own count" or "own check".

## How this was checked

- Dataset cards, file trees and licence tags through the Hugging Face API and `hf_fs`; GitHub trees and licences through the GitHub API; Zenodo through its record page and API.
- Zip archives on Hugging Face were inspected with HTTP range requests (central directory plus single members), so no archive was downloaded in full. "TextGrid count" is the number of `.TextGrid` entries in the archive.
- Common Voice 27.0 per-language validated counts come from `datasets/scripted-speech/cv-corpus-27.0-2026-09-11.json` in `github.com/common-voice/cv-dataset`. The clip lists themselves (`validated.tsv`, splits) were not available, so every coverage figure is a ratio of counts, not an intersection of clip IDs. It is an upper bound: a TextGrid for a clip that CV has since removed still counts.
- FLEURS coverage was computed by joining the file names in `google/fleurs` `data/<lang>/{train,dev,test}.tsv` with the TextGrid names (exact intersection).
- Papers were read as PDF or HTML text. Where a number comes from a single-author preprint it is flagged.
- The repo already holds `docs/project/notes/mfa-model-coverage.md` (MFA model coverage per language) and `docs/project/notes/forced-alignment.md`; this note does not repeat them. `forced-alignment.md` already lists VoxCommunis TextGrids as prior work and plans to re-align CV 27.0 itself, using the shipped TextGrids as a cross-check.

## Findings in short

1. **Common Voice: ready alignments exist for all 31 requested languages** (the 29 plus `it` and `ca`). VoxCommunis (`pacscilab/VoxCommunis`, CC0) publishes word and phone TextGrids named exactly like the CV clips (`common_voice_gn_26722864.TextGrid`). Each archive is a snapshot of the validated clips of one older CV release (16 to 21), so the match with CV 27.0 is partial. TextGrid count over CV 27.0 validated clips:
   - >=95%: ba 99%, bn 98%, cv 99%, cy 99%, it 98%, ky 98%, lg 100%, mn 98%, sr 97%, ta 99%, tt 96%, uz 98%, yue 100%, zh-TW 98% (14 languages)
   - 90-94%: cs 93%, el 91%, et 92%, fi 90% (4 languages)
   - 80-89%: kmr 88%, uk 89% (2 languages)
   - below 80%: ab 31%, bg 79%, ca 78%, eu 57%, gn 72%, hsb 69%, hu 67%, hy 56%, ka 55%, ro 79%, ug 43% (11 languages)
   No accuracy evaluation of these alignments is published. The Catalan model behind the `ca` TextGrids is known to be defective (see the Catalan note below).
2. **FLEURS: ready alignments exist for 21 of the 23 languages.** `mahesh27/fleurs-textgrids` (Hugging Face, EMNLP Findings 2026 paper, Apache-2.0 tag) has word and phone TextGrids for 82 FLEURS languages. All requested languages are covered except **`bs` and `sr`**. For the 21 covered languages dev and test are complete bar two clips (`cy` test, `ta` dev), and train is complete bar four clips except `cy` (85%). Method is CTC segmentation with a fine-tuned MMS-300M phoneme model, not HMM alignment; accuracy is only checked with reference-free metrics.
3. **VoxPopuli (cs, et, fi, hr, hu, ro, it): nothing published at word or phone level.** The corpus ships utterance segments and VAD intervals only. No third-party word alignment of the transcribed part was found.
4. **MLS Italian: nothing published.** MLS ships segment start and end times inside the source audiobook, no word timing. The only word alignments of MLS found are English (`ntt123/aligned_mls_eng`) and an unofficial 20,000 h bundle (`AAdonis/multilingual_audio_alignments`) that has an Italian config but whose sources, clip IDs and licence are not documented.
5. **Other published sets are dominated by VoxCommunis for our languages:** MSWC alignments (16 of our CV languages, older Common Voice, graphemic flat-start models, smaller subsets), Common Phone (Italian only, about 20 h), the 2020 JRMeyer repo (17 of our languages, superseded). Mozilla itself ships no timings.
6. **Universal aligner:** `torchaudio.pipelines.MMS_FA` (or `ctc-forced-aligner` with the same weights) is the only option that covers all 33 languages; the weights are CC BY-NC 4.0. On English TIMIT it has a mean word-boundary error of 37 to 43 ms against about 19 to 20 ms for MFA, and it places words late at the start (median +40 ms) and early at the end (median -18 ms). No boundary accuracy is published for any of our languages. Licence-clean options exist only for a few languages: `Qwen3-ForcedAligner-0.6B` (Apache-2.0) covers `it`, `yue` and `zh` among ours on an 80 ms grid.

## Summary by corpus and language

### Common Voice 27.0

All files are keyed by the CV clip ID, so they map to our clips by file name stem.
"Clip set of" is the CV release whose validated clips were aligned (the `textgridsNN` part of the name); the acoustic model can be older (`acousticNN`, visible in the archive name).
Release cut-off dates (from `cv-dataset`): 16.0 on 2023-12-06, 17.0 on 2024-03-15, 19.0 on 2024-09-13, 20.0 on 2024-12-06, 21.0 on 2025-03-14, 27.0 on 2026-09-11.
Every language has at least one archive; `yue` has two (`yue_epi_textgrids19_acoustic19` with 190,581 TextGrids, and the toned `yue_vxc` one that is listed).
`hy` is `hy-AM` in the archive names.

| CV code | VoxCommunis archive (`textgrids/`) | Clip set of | TextGrids | CV 27.0 validated | Ratio | Lexicon source | MSWC TextGrids (own count) |
|---|---|---|---:|---:|---:|---|---:|
| ab | `ab_xpf_textgrids17_acoustic16` | CV 17 | 41,976 | 135,878 | 31% | XPF | none |
| ba | `ba_xpf_textgrids17_acoustic16` | CV 17 | 209,210 | 210,466 | 99% | XPF | none |
| bg | `bg_xpf_textgrids16_acoustic16` | CV 16 | 9,210 | 11,619 | 79% | XPF | none |
| bn | `bn_epi_textgrids17_acoustic17` | CV 17 | 43,993 | 44,795 | 98% | Epitran | none |
| ca | `ca_vxc_textgrids17_acoustic16` | CV 17 | 1,823,815 | 2,352,488 | 78% | custom (model defective, see notes) | 328,365 |
| cs | `cs_xpf_textgrids17_acoustic17` | CV 17 | 61,364 | 65,867 | 93% | XPF | 24,015 |
| cv | `cv_xpf_textgrids17_acoustic17` | CV 17 | 17,329 | 17,510 | 99% | XPF | 2,424 |
| cy | `cy_cvu_textgrids20_acoustic20` | CV 20 | 90,323 | 90,894 | 99% | CV Utils | 64,329 |
| el | `el_xpf_textgrids16_acoustic16` | CV 16 | 15,994 | 17,653 | 91% | XPF | 5,827 |
| et | `et_cvu_textgrids20_acoustic20` | CV 20 | 26,105 | 28,375 | 92% | CV Utils | 10,096 |
| eu | `eu_xpf_textgrids17_acoustic17` | CV 17 | 179,010 | 312,998 | 57% | XPF | 61,884 |
| fi | `fi_cvu_textgrids20_acoustic20` | CV 20 | 11,095 | 12,310 | 90% | CV Utils | none |
| gn | `gn_xpf_textgrids17_acoustic17` | CV 17 | 2,909 | 4,048 | 72% | XPF | 432 |
| hsb | `hsb_xpf_textgrids17_acoustic17` | CV 17 | 1,423 | 2,066 | 69% | XPF | none |
| hu | `hu_xpf_textgrids17_acoustic17` | CV 17 | 60,346 | 90,347 | 67% | XPF | none |
| hy | `hy-AM_xpf_textgrids17_acoustic17` | CV 17 | 14,806 | 26,369 | 56% | XPF | none |
| it | `it_vxc_textgrids17_acoustic17` | CV 17 | 236,483 | 240,628 | 98% | custom | 83,650 |
| ka | `ka_xpf_textgrids17_acoustic16` | CV 17 | 97,090 | 177,384 | 55% | XPF | 2,060 |
| kmr | `kmr_epi_textgrids17_acoustic17` | CV 17 | 59,776 | 68,035 | 88% | Epitran | none |
| ky | `ky_epi_textgrids17_acoustic17` | CV 17 | 30,180 | 30,842 | 98% | Epitran | 9,179 |
| lg | `lg_vxc_textgrids20_acoustic20` | CV 20 | 271,470 | 271,951 | 100% | custom | none |
| mn | `mn_epi_textgrids19_acoustic19` | CV 19 | 33,036 | 33,761 | 98% | Epitran | 7,229 |
| ro | `ro_xpf_textgrids17_acoustic17` | CV 17 | 17,737 | 22,468 | 79% | XPF | 4,557 |
| sr | `sr_chr_textgrid20_acoustic17` | CV 20 | 8,174 | 8,425 | 97% | Charsiu G2P | none |
| ta | `ta_epi_textgrids17_acoustic17` | CV 17 | 134,911 | 136,732 | 99% | Epitran | 12,161 |
| tt | `tt_xpf_textgrids20_acoustic20` | CV 20 | 29,455 | 30,555 | 96% | XPF | 25,582 |
| ug | `ug_xpf_textgrids17_acoustic17` | CV 17 | 121,251 | 281,142 | 43% | XPF | none |
| uk | `uk_xpf_textgrids17_acoustic17` | CV 17 | 75,485 | 84,371 | 89% | XPF | 16,542 |
| uz | `uz_epi_textgrids17_acoustic17` | CV 17 | 86,294 | 87,849 | 98% | Epitran | none |
| yue | `yue_vxc_textgrids21_acoustic21_toned` | CV 21 | 190,934 | 191,548 | 100% | custom, toned | none |
| zh-TW | `zh-TW_mfa_textgrids21_acoustic21_toned` | CV 21 | 84,116 | 85,570 | 98% | MFA Mandarin, toned | none |

Reading the table:

- Ratio is TextGrids over CV 27.0 validated clips (own count). It is an upper bound on the share of the 27.0 validated clips that have a TextGrid.
- Archives cover validated clips only: clips in `other.tsv` and `invalidated.tsv` are never covered.
- Where the ratio is low, the language grew after the snapshot (for example `ab`: 41,982 validated clips in the VoxCommunis tables of CV 17, 135,878 in CV 27.0).
- CV 27.0 `dev` and `test` splits are small (for example 14,159 `ab` test clips of 135,878 validated); whether they fall inside the old snapshots can only be known by joining with `test.tsv`/`dev.tsv`.
- Total download for the 31 archives: about 3.97 GB (2.16 GB without `ca`, which is 1.8 GB).

### FLEURS

`mahesh27/fleurs-textgrids`, one `textgrids.zip` (491.6 MB, 320,864 TextGrids, 82 language folders).
Names are `textgrids/<fleurs_lang>/<id>.TextGrid`, where `<id>` is the stem of the `file_name` column of `google/fleurs` (checked on `cy_gb`: dev 447 of 447, test 1020 of 1021, train 2898 of 3427).
Coverage below is an exact join with the FLEURS TSVs.

| FLEURS code | Folder | TextGrids | train | dev | test | Remark |
|---|---|---:|---:|---:|---:|---|
| bg | `bg_bg` | 4,026 | 2973/2973 | 395/395 | 658/658 | complete |
| bn | `bn_in` | 4,328 | 3006/3006 | 402/402 | 920/920 | complete |
| bs | `bs_ba` | none | 0/3091 | 0/400 | 0/925 | absent |
| ca | `ca_es` | 3,644 | 2300/2300 | 404/404 | 940/940 | complete |
| cs | `cs_cz` | 3,839 | 2811/2811 | 305/305 | 723/723 | complete |
| cy | `cy_gb` | 4,365 | 2898/3427 | 447/447 | 1020/1021 | train 15% missing |
| el | `el_gr` | 4,136 | 3215/3215 | 271/271 | 650/650 | complete |
| et | `et_ee` | 3,781 | 2501/2501 | 387/387 | 893/893 | complete |
| fi | `fi_fi` | 4,037 | 2704/2704 | 415/415 | 918/918 | complete |
| hr | `hr_hr` | 4,750 | 3459/3461 | 377/377 | 914/914 | complete |
| hu | `hu_hu` | 4,407 | 3095/3095 | 407/407 | 905/905 | complete |
| hy | `hy_am` | 4,379 | 3052/3053 | 395/395 | 932/932 | complete |
| it | `it_it` | 4,286 | 3030/3030 | 391/391 | 865/865 | complete |
| ka | `ka_ge` | 2,879 | 1491/1491 | 409/409 | 979/979 | complete |
| ky | `ky_kg` | 4,217 | 2818/2818 | 422/422 | 977/977 | complete |
| lg | `lg_ug` | 3,507 | 2478/2478 | 306/306 | 723/723 | complete |
| mn | `mn_mn` | 4,428 | 3074/3074 | 405/405 | 949/949 | complete |
| ro | `ro_ro` | 4,161 | 2891/2891 | 387/387 | 883/883 | complete |
| sr | `sr_rs` | none | 0/2944 | 0/290 | 0/700 | absent |
| ta | `ta_in` | 3,333 | 2366/2367 | 376/377 | 591/591 | complete |
| uk | `uk_ua` | 3,885 | 2810/2810 | 325/325 | 750/750 | complete |
| uz | `uz_uz` | 4,168 | 2943/2943 | 363/363 | 862/862 | complete |
| yue | `yue_hant_hk` | 3,120 | 1939/1939 | 362/362 | 819/819 | complete |

`bs` (`bs_ba`) and `sr` (`sr_rs`) are not in the archive (also absent from the card's language list, which has `slv`, `hrv` and `mkd` but no `bos` or `srp`).

### VoxPopuli and MLS

| Corpus | Languages (transcribed hours) | Published word or phone alignment | What exists instead |
|---|---|---|---|
| VoxPopuli | it 91 h, ro 89 h, hu 63 h, cs 62 h, hr 43 h, fi 27 h, et 3 h | none found | utterance segments (about 197 s paragraphs cut into utterances), per-segment VAD intervals in the annotation tables (repo note, `docs/project/notes/datasets.md`); ASR hypotheses |
| MLS | it 247.4 h train, 5.2 h dev, 5.3 h test | none found | `begin_time` and `end_time` of each segment in the source audiobook, `original_path`, transcripts |

Hours from the VoxPopuli README and the MLS dataset card. VoxPopuli data is CC0 (plus the European Parliament legal notice for the raw audio) and MLS is CC BY 4.0, per their Hugging Face cards.

## Per-set notes

### VoxCommunis (Common Voice, 31 of 31 languages)

- **What:** `pacscilab/VoxCommunis` on Hugging Face, the successor of the OSF release of Ahn and Chodroff (LREC 2022). Folders: `acoustic_models/`, `lexicons/`, `textgrids/`, `speaker_files/`, `similarity_scores/`. Code in `github.com/pacscilab/voxcommunis` (MPL-2.0).
- **Licence:** CC0 1.0 (card tag and README). Dataset last modified 2026-07-19.
- **Level and format:** Praat TextGrids with two interval tiers, `words` and `phones`. Silence is an interval with empty text in both tiers. TextGrid `xmax` equals the clip duration (checked on `common_voice_gn_26722864`, 2.8155 s). One zip per language, flat list of `common_voice_<lang>_<id>.TextGrid`.
- **Method:** per-language MFA GMM-HMM trained on the validated CV data itself (LREC 2022: MFA 2.0.0b9, 40 monophone iterations, 35 LDA+MLLT iterations, two speaker-adapted rounds with fMLLR, 25 ms windows with a 10 ms shift, speaker IDs from the CV client ID). Later releases were rebuilt with newer MFA (the repo notes cite 2.2.17 trainers); the version per language is in the model's `meta.json`, not in the archive name. The lexicon comes from rule-based G2P: Epitran (`epi`), XPF (`xpf`), Charsiu G2P (`chr`), `commonvoice-utils` (`cvu`), the MFA G2P (`mfa`) or hand-built dictionaries (`vxc`), per the card.
- **Resolution:** 10 ms (boundaries on a 0.01 s grid in the sample).
- **Known quality evidence:** none. The LREC 2022 paper evaluates through vowel formant analysis only; no boundary error against manual labels is reported. The paper notes the MP3 source as a limitation. The VoxCommunis pipeline CSV (`vxc_pipeline/VoxCommunis_Info.csv`) carries reviewer notes with status `?maybe` for `zh-TW` ("Accents too variable"), `et` ("Not good enough G2P to figure out superlong segments in Estonian") and `fi` ("Chr vowel symbols weird for Finnish"); archives for all three exist on Hugging Face, so the notes may be stale or the problems accepted. Not resolved.
- **Own check on `gn` (2,909 TextGrids):** the word tier is contiguous (87% of inter-word gaps are exactly 0 ms, p90 30 ms), clips have a median leading silence of 0.76 s and trailing 0.79 s, median speech share per clip 0.59. So Common Voice clips are about 40% non-speech, which is why alignments matter for VAD labels.
- **Missing pieces for filling gaps:** `acoustic_models/` holds all 31 models (about 61 MB each, `ca`, `eu`, `ba`, `it`, `lg`, `yue` about 92 MB) and `lexicons/` holds 30 of the 31 lexicons (no `ca` lexicon file; the `it` lexicon is `italian.dict` per the repo notes). New CV sentences after the snapshot contain words the lexicon lacks, so re-aligning the missing clips with the same model needs a G2P fallback (covered in `mfa-model-coverage.md`).
- **Catalan:** 1,823,815 TextGrids. Sample `common_voice_ca_37801586.TextGrid` (own check): word tier plausible with silence intervals, phone labels contain glued symbols such as `ə_`. The repo notes (`mfa-model-coverage.md`) report `ca_vxc_acoustic16` as defective (2,880 "phones", mis-parsed lexicon). Treat the word tier as unverified and the phone tier as unusable.
- **Clip ID mapping:** direct by stem. Speakers deleted from CV were dropped from the VoxCommunis tables (`speaker_skiplist.txt` in the pipeline).

### MSWC alignments (Common Voice, 16 of our languages)

- **What:** Mazumder et al., "Multilingual Spoken Words Corpus", NeurIPS 2021 Datasets and Benchmarks. Alignments for 50 languages as `alignments/<code>.tar.gz` at `https://mswc.mlcommons-storage.org/` (mirrors on Alibaba OSS and Google Cloud, linked from `mlcommons.org/datasets/multilingual-spoken-words`). Tarballs carry a `Last-Modified` of 2024-06-04.
- **Licence:** CC BY 4.0.
- **Overlap with our CV languages:** `ca`, `it`, `eu`, `cy`, `tt`, `cs`, `uk`, `et`, `mn`, `ky`, `el`, `ro`, `cv`, `ka`, `ta`, `gn`. Not covered: `ab ba bg bn fi hsb hu hy kmr lg sr ug uz yue zh-TW`.
- **Level and format:** word and phone TextGrids, one folder per clip (`<code>/common_voice_<lang>_<id>/common-voice-<lang>-<id>.TextGrid`), whole sentence covered "not restricted to the keywords". TextGrid counts (own count) are in the CV table; the counts are well below CV 27.0 validated (for example `cs` 24,015, `ka` 2,060 of 177,384).
- **Method:** MFA flat start trained only on the Common Voice data, grapheme lexicons, Baum-Welch. No external acoustic model.
- **CV release:** the paper says "the validated subset of Common Voice version 3". The clip IDs in the `gn` tarball (26.35 to 26.6 million) do not look like a version 3 release, so the release is treated as unknown.
- **Quality evidence:** none against manual boundaries. The paper says "Since we cannot manually validate the timing estimates produced by forced alignment, we provide an algorithm to detect outliers", and finds that on 75 English, Spanish and German keywords an average of 23% of the 50 furthest clips are erroneous.
- **Own check on `gn` (432 TextGrids, all also in VoxCommunis `gn`):** 96% of clips have a leading-silence interval (VoxCommunis 100%); the one sample I read had its first phone `J` spanning 0 to 0.76 s. On the 423 overlapping clips with equal word counts the word boundaries of the two MFA runs differ by a median 10 ms, mean 77 ms, 13% above 100 ms and 10% above 200 ms. That measures disagreement, not error, but it bounds how much to trust either.
- **Verdict:** older, smaller and graphemic; no language in the list is better served by MSWC than by VoxCommunis, except as a second opinion.

### Common Phone (Common Voice, `it` only)

- **What:** Klumpp et al., LREC 2022; Zenodo 5846137 (`cp-1-0.tgz`, 13.3 GB, 2022-01-17) and `pklumpp/CommonPhoneDataset` on Hugging Face. Six languages (en, de, fr, it, es, ru), 116.5 h.
- **Licence:** CC0 (Common Voice legal terms apply).
- **Italian:** 14.6 h train, 2.5 h dev, 2.5 h test; 1,031, 176 and 178 speakers. A small subset of CV (derived from "Common Voice, revision 7.0"), with its own speaker-disjoint splits, not CV's.
- **Level, method:** time-aligned IPA phone labels (101 symbols incl. silence) from the BAS web services pipeline (G2P-MAUS, no ASR), as TextGrids with mp3 and wav. Phone level; word tier not confirmed.
- **Quality evidence:** none found for the alignment; MAUS itself is a published aligner (mean word-boundary error 17.89 ms on TIMIT in the MFA 3.0 paper).
- **Clip ID mapping:** not verified (the Hugging Face rows show speaker and text, not the CV file name; the tarball was not opened).
- **Verdict:** too small to matter for 98%-covered `it`, but it is an independent MAUS-based second opinion for about 19.6 h of Italian.

### JRMeyer/common-voice-forced-alignments (2020)

- Repo `github.com/JRMeyer/common-voice-forced-alignments`, CC0, last commit 2020-10-30. MFA models trained per language, flat start, TextGrids grouped per speaker ID folder (`ab/alignments/<client_id>/common_voice_ab_<id>.TextGrid`), with `unaligned.txt` and logs. The CV version is not stated. The README says: "The alignments are not guaranteed to be perfect".
- Overlap with our languages: `ab ca cs cv cy el et eu it ka ky mn ro ta tt uk zh-TW`. All are also in VoxCommunis with newer and larger sets. Superseded.

### FLEURS TextGrids (`mahesh27/fleurs-textgrids`)

- **What:** Akavarapu, Daniel and Jaeger, "Phoneme- and Word-Level Metrics Using Self-Supervised Speech Representations for Forced Alignment Evaluation", Findings of EMNLP 2026, pages 5865 to 5892. Dataset created 2026-09-01, last modified 2026-11-12. Companion datasets: `mahesh27/fleurs-ipa` (IPA transcriptions and `word_segmented`), model `mahesh27/mms-300m-ipa-fleurs`, code `github.com/mahesh-ak/forced-aligner-metrics` (Apache-2.0).
- **Licence:** Apache-2.0 on the dataset, the model and the code. The model is fine-tuned from `facebook/mms-300m`, which is CC BY-NC 4.0 (the model's own base-model tag); the two licences do not agree. This falls under the project's open legal question on NC weights.
- **Level and format:** word and phone tiers (`words` in the usual script, `phones` in IPA). The TextGrids are written in the short Praat format. Archive layout `textgrids/<fleurs_lang>/<id>.TextGrid`.
- **Method:** a multilingual phoneme-recognition model (MMS-300M, language adapters `adapter.<lang>.bin`, trained on 85 FLEURS languages) provides CTC posteriors; CTC segmentation (Kürzinger et al. 2020) places phone and word boundaries; trailing-silence trimming and sanity checks follow. IPA transcripts come from Epitran and XPF, numerals are expanded with a heuristic (values from 1200 to 2050 are read as years). The latest TextGrids come from `forced-aligner-metrics` v2.1.0.
- **Resolution:** CTC frames of 20 ms (the paper calls it "20 ms frame resolution").
- **Quality evidence:** reference-free only on FLEURS. On 85 FLEURS languages the CTC alignments score PCMI 0.24 against 0.25 for MFA (82 languages) and WACS 0.19 against 0.14, and MFA shows a bimodal split between failed and successful languages (Table 1 of the paper; the card says it "outperforms MFA in 71/82 benchmarked languages in both PCMI and WACS"); the metrics correlate with a gold-based error (AAS) on 45 DoReCo languages (Pearson r of -0.78 for PCMI, -0.62 to -0.67 for WACS). On two Caucasian test languages with manual boundaries (Archi, Rutul) the paper reports AAS of about 45 to 70 ms after silence correction; Archi fell from 88.5 to 46.3 ms when 44 s of "excess silence" was removed. No gold-boundary error exists for any of our FLEURS languages.
- **Own check on 4 languages (12 files each, `cy`, `ro`, `ta`, `it`):** unlike MFA output the word tier has gaps between words (median 40 to 70 ms, 26% to 67% of gaps at most 50 ms, p90 100 to 350 ms) and clips carry about 0.6 to 2 s of leading and trailing silence (median speech share 0.57 to 0.74). Many empty intervals of 0.1 to 40 ms interleave the words. A VAD label built from non-empty word intervals needs a gap-bridging rule.
- **Clip ID mapping:** by FLEURS `file_name` stem. FLEURS is CC BY 4.0.
- **Missing:** `bs` and `sr` (not aligned by the authors), plus the 20 FLEURS languages they left out.

### Checked and rejected

- **Mozilla Common Voice:** no timings. A CV release holds `train/dev/test/validated/invalidated/other/reported.tsv`, `clip_durations.tsv` (since 16.1: file name and duration only), `validated_sentences.tsv` and `unvalidated_sentences.tsv`. The `segment` column is a dataset-segment label, not a time (`cv-dataset`, `datasets/scripted-speech/README.md`). CV 27.0 was released 2026-09-16 (295 languages, 29,295 validated hours).
- **Charsiu TextGrid releases:** English Common Voice (about 860k utterances) and several Mandarin corpora (MagicData, Aishell-1, STCMDS, Datatang, THCHS-30, PrimeWords), no `zh-TW` Common Voice (`misc/data.md` in `lingjzhu/charsiu`).
- **VoxPopuli:** the card describes how segments were cut ("aligning the full-event source speech audio with the transcripts", speaker diarisation to fix official timestamps) and that utterances were filtered by ASR force-alignment, but only segment manifests are published. `AdoCleanCode/spanish_voxpopuli_aligned` is Spanish.
- **Granary (NVIDIA) and MOSEL:** pseudo-labelled segments for 25 European languages including VoxPopuli audio; the data is segment-level (the paper takes segment timestamps from Whisper or Parakeet) and the card documents no word timings (`nvidia/Granary` card, arXiv 2505.13404).
- **Emilia, YODAS:** other corpora (Emilia covers six languages: en, zh, de, fr, ja, ko), none of ours.
- **`AAdonis/multilingual_audio_alignments` (also `weilin2468/...`, `takuM23/...`):** MFA word and phone alignments for 13 languages with audio embedded, CC BY 4.0 tag; the Italian config is about 340 GB in 78 parquet files. Samples are re-segmented at `<unk>` and `spn` boundaries, the card has no Italian row in its source table and no clip ID column is documented, so the rows cannot be mapped back to MLS or CV clips reliably. Not used.
- **MLS word alignments:** `ntt123/aligned_mls_eng` is English only. per its ACL 2026 paper Qwen3-ForcedAligner was trained on MFA pseudo-timestamps of MLS (Italian among them), but those are not released.

## Universal aligners

No model chosen yet for the languages without a ready source. The options below need no per-language acoustic model.

### Coverage of our languages

The MMS language-coverage table (`dl.fbaipublicfiles.com/mms/misc/language_coverage_mms.html`, 1,162 languages with ASR) lists every language we need: `abk bak bul ben ces chv cym ell est eus fin grn hsb hun hye kat kmr kir lug mon ron srp tam tat uig ukr uzb yue cmn ita cat bos hrv` all appear with the ASR tick. That is the best available proxy for `MMS_FA` coverage (the aligner is trained on 1,130 languages with romanised text; the torchaudio page says 31,000 h, the tutorial says 23,000 h).

### Options

| Option | Covers of ours | Boundary resolution | Licence (code / weights) | Notes |
|---|---|---|---|---|
| `torchaudio.pipelines.MMS_FA` (wav2vec2 CTC, uroman text, `<star>` token) | all (through romanisation) | 20 ms | BSD-2-Clause (torchaudio) / **CC BY-NC 4.0** weights; uroman has an MIT-style licence with an acknowledgement clause | Han/CJK text needs prior word segmentation (torchaudio tutorial). Not benchmarked on any of our languages. |
| `ctc-forced-aligner` (MahmoudAshraf97) with `MahmoudAshraf/mms-300m-1130-forced-aligner` | all | 20 ms | BSD-2-Clause / **CC BY-NC 4.0** | Same acoustic model as `MMS_FA` (300M, 1,130 languages), less memory, sentence, word or character output. Defaults pad the last word (see bias below); a star only at the edges works better. |
| `mahesh27/mms-300m-ipa-fleurs` + `CTCAligner` (`forced-aligner-metrics`) | the 82 FLEURS languages with an adapter (all of ours except `bs`, `sr`; also usable for VoxPopuli cs, et, fi, hr, hu, ro, it) | 20 ms | Apache-2.0 / Apache-2.0 tag, base `facebook/mms-300m` is CC BY-NC 4.0 | Needs IPA text (Epitran or XPF). Domain is FLEURS read speech. Not tested on VoxPopuli or CV. |
| `facebook/wav2vec2-xlsr-53-espeak-cv-ft` (phoneme CTC) | any language through a phonemiser | 20 ms | Apache-2.0 model; **espeak-ng (the usual phonemiser) is GPL-3.0** | Fine-tuned on multilingual Common Voice with espeak phoneme labels (Xu, Baevski, Auli 2021). Per-language phoneme sets mapped by articulatory features. No published boundary accuracy found. |
| `Qwen/Qwen3-ForcedAligner-0.6B` | `it`, `yue`, `zh` (Mandarin, for `zh-TW`) only | 80 ms | Apache-2.0 / Apache-2.0 | Eleven languages: zh, en, yue, fr, de, it, ja, ko, pt, ru, es. Not usable for the rest. |
| Omnilingual ASR CTC (`omniASR_CTC_*`, Meta, 2025) | 1,600+ languages, character vocabulary | 20 ms | Apache-2.0 / Apache-2.0 | Released as ASR, no forced-alignment recipe in the README, only listed (not benchmarked) in the aligner survey below. Untested here. |
| Charsiu (`lingjzhu/charsiu`) | none of the 31 (aligner models exist for English and Mandarin only: `en_w2v2_fc_10ms`, `zh_xlsr_fc_10ms`) | 10 ms | MIT code / no licence stated on the model cards | The README table marks German, Spanish, Cantonese and others "TBD". `charsiu/g2p_multilingual_*` are G2P models, not aligners. |
| MWA `MLSpeech/Multilingual-Word-Aligner` (Interspeech 2026) | all MMS languages, but trained on American English (TIMIT, Buckeye) | 10 ms | **CC BY-NC 4.0** code and weights | Built on MMS-FA features. Not evaluated on non-English here. |
| MFA with the VoxCommunis or official models | the per-language route; see `mfa-model-coverage.md` | 10 ms | MIT code; models CC0 (`CV` models) or CC BY 4.0 (`*_mfa`; `mandarin_mfa` and `czech_mfa` were trained on CC BY-NC-ND corpora, see `mfa-model-coverage.md`) | Pretrained `*_mfa` models: Bulgarian, Czech, Croatian, Serbo-Croatian, Ukrainian and others (MFA 3.0 paper, mfa-models docs). |
| NeMo Forced Aligner (NFA) and Parakeet-TDT v3 | NFA works with NeMo's CTC-based ASR models, one per language; Parakeet v3 (CC BY 4.0, 25 languages incl. bg cs el et fi hr hu it ro uk) is a TDT model that emits its own ASR timestamps | 80 ms | Apache-2.0 code (NeMo repo) | Parakeet timestamps follow the model's own hypothesis, not a given transcript; whether NFA can force-align with the TDT model was not confirmed. NeMo English scored 78 ms on TIMIT. |

### Reported boundary accuracy

All figures are English (TIMIT unless stated); no source reports any of our languages. "MMS" is the torchaudio `MMS_FA` procedure unless stated.

| Aligner | Mean word-boundary error | Share of boundaries within | Source |
|---|---:|---|---|
| MFA 3.0 `english_us_arpa` | 19.93 ms (TIMIT), 21.75 ms (Buckeye) | 44.99% within 10 ms, 66.50% within 25 ms (TIMIT) | MFA 3.0 paper, arXiv 2606.18466 |
| MFA `english_us_arpa` | 19.1 ms | 68.2% within 20 ms | Zolkepli, arXiv 2610.17782 (single-author preprint) |
| MAUS | 17.89 ms (TIMIT), 32.78 ms (Buckeye) | 51.96% within 10 ms (TIMIT) | MFA 3.0 paper |
| Charsiu (English) | 27.18 ms | 33.73% within 10 ms (TIMIT) | MFA 3.0 paper |
| MMS (`MMS_FA`) | 43.06 ms (TIMIT), 49.54 ms (Buckeye) | 13.05% within 10 ms, 26.52% within 25 ms (TIMIT) | MFA 3.0 paper |
| MMS (`MMS_FA`) | 37.5 ms | 35.0% within 20 ms | Zolkepli |
| MMS with `ctc-forced-aligner` defaults | 46.8 ms | 31.0% within 20 ms | Zolkepli |
| Qwen3-ForcedAligner | 30.1 ms | 41.0% within 20 ms | Zolkepli |
| NeMo (English) | 78.24 ms | 7.61% within 10 ms (TIMIT) | MFA 3.0 paper |
| WhisperX | 110.04 ms | 1.95% within 10 ms (TIMIT) | MFA 3.0 paper |

- **Telephone bandwidth (TIMIT limited to 8 kHz):** MFA 25.3 ms, MMS 37.9 ms (clean 37.5 ms), `ctc-forced-aligner` 47.1 ms, Qwen3-ForcedAligner 52.7 ms (Zolkepli, Table 5). The CTC aligners hardly move; this matters little for us since labels are made on the 16 kHz originals.
- **Systematic bias of CTC aligners (Zolkepli):** with the torchaudio procedure words start a median 40 ms late and end 18 ms early; `ctc-forced-aligner` defaults start 34 ms late, end 22 ms early, and pad the last word so it ends a median 135 ms after the human end. MFA and Qwen3-ForcedAligner sit within a few milliseconds of zero. The paper's explanation: the blank token takes most frames inside a word. A speech/non-speech label built from CTC word intervals therefore under-labels speech by roughly 60 ms per word.
- **Silence absorption:** the FLEURS-aligner paper reports systematic silence absorption in CTC alignments (Archi AAS 88.5 ms to 46.3 ms after correction), the failure that matters most for VAD labels.
- **MMS provenance:** the MMS authors judged their alignments only through downstream error rates, never against boundaries (Zolkepli's reading of Pratap et al. 2023).
- **Gaps in the evidence:** Zolkepli states that no system, open or commercial, publishes word-boundary timing accuracy for Malay, Indonesian or Tamil. His one Cantonese result is for his own trained model on 16 clips. Hand-annotated boundaries for most of our languages (Basque, Welsh, Estonian and so on) were not found.

### Licence summary for the project's open legal question

- Clean for release (Apache-2.0, MIT, BSD, CC0, CC BY): MFA code (MIT), VoxCommunis models and TextGrids (CC0), MFA `*_mfa` models (CC BY 4.0; `mandarin_mfa` and `czech_mfa` carry the CC BY-NC-ND training-corpus caveat in `mfa-model-coverage.md`), Qwen3-ForcedAligner (Apache-2.0), Omnilingual ASR (Apache-2.0), `torchaudio` and `ctc-forced-aligner` code (BSD-2-Clause), uroman (MIT-style plus acknowledgement).
- Non-commercial weights: MMS (`MMS_FA`, `mms-300m-1130-forced-aligner`, `mms-1b-all`, `mms-300m`; CC BY-NC 4.0), MWA (CC BY-NC 4.0). The `mahesh27` models and FLEURS TextGrids derive from `mms-300m` while tagged Apache-2.0.
- GPL: `espeak-ng` (GPL-3.0), the usual phonemiser for the xlsr-53 espeak phoneme model. `commonvoice-utils` (AGPL-3.0, used to build the `cvu` lexicons) is noted in `mfa-model-coverage.md`.
- No licence stated: Charsiu model cards.

## What remains without a ready source

| Corpus | Languages | Gap |
|---|---|---|
| Common Voice | `ab` (31%), `ug` (43%), `ka` (55%), `hy` (56%), `eu` (57%), `hu` (67%), `hsb` (69%), `gn` (72%), `ca` (78%, defective model), `ro` (79%), `bg` (79%) | newer clips of the language after the VoxCommunis snapshot |
| Common Voice | all 31 | clips in `other.tsv` and `invalidated.tsv`, and any clip whose CV 27.0 split assignment is not in the old snapshot (needs a join with the real TSVs) |
| FLEURS | `bs`, `sr` | no ready alignment; options: MFA `serbocroatian_mfa` (per `mfa-model-coverage.md`) or a universal aligner |
| VoxPopuli | cs, et, fi, hr, hu, ro, it | none published; align locally (MFA models for cs, hr, it, hu, ro exist, see `mfa-model-coverage.md`; a universal aligner for et, fi) |
| MLS | it | none published; align locally |

## Not verified and not done

- No CV 27.0 clip list was joined against the VoxCommunis TextGrid names; the coverage ratios are count ratios. A one-hour check against `validated.tsv`, `train.tsv`, `dev.tsv` and `test.tsv` would give the exact share per split.
- No VoxCommunis or FLEURS TextGrid was compared with hand-labelled boundaries; no such labels exist in the repo for these languages. The existing hand-check protocol in ADR 0025 (25 clips per language, onsets and offsets within 20 and 50 ms) is the way to judge any of these sets.
- The MFA version used for each VoxCommunis archive was not read (it is in the matching acoustic model `meta.json`).
- MSWC release version (paper: "version 3") and its relation to current clip IDs.
- Common Phone clip names and whether it has a word tier.
- Whether the `yue_epi` and `yue_vxc` TextGrids differ materially, and the status of the `et`, `fi` and `zh-TW` notes in the VoxCommunis pipeline CSV.
- Omnilingual ASR CTC and `xlsr-53-espeak` as aligners: no boundary accuracy found.
- The Zolkepli and Weber et al. figures are preprints (arXiv 2610.17782; MWA Interspeech 2026); the MFA 3.0 paper is also a preprint (arXiv 2606.18466).
- `torchaudio` documentation version read: 2.8.0 (the tutorial and the `MMS_FA` page).

## Sources

- VoxCommunis dataset and card: <https://huggingface.co/datasets/pacscilab/VoxCommunis> (`textgrids/`, `acoustic_models/`, `lexicons/`; head 2026-07-19); code: <https://github.com/pacscilab/voxcommunis> (`vxc_pipeline/VoxCommunis_Info.csv`, MPL-2.0).
- Ahn and Chodroff 2022, "VoxCommunis: A Corpus for Cross-linguistic Phonetic Analysis", LREC 2022: <https://aclanthology.org/2022.lrec-1.566/>.
- Common Voice release statistics and file layout: <https://github.com/common-voice/cv-dataset> (`datasets/scripted-speech/cv-corpus-27.0-2026-09-11.json`, `README.md`, `CHANGELOG.md`); Mozilla Data Collective: <https://mozilladatacollective.com/>.
- Multilingual Spoken Words Corpus: paper <https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/fe131d7f5a6b38b23cc967316c13dae2-Paper-round2.pdf>; downloads <https://mlcommons.org/datasets/multilingual-spoken-words>; alignments `https://mswc.mlcommons-storage.org/alignments/<code>.tar.gz`; Hugging Face card <https://huggingface.co/datasets/MLCommons/ml_spoken_words>; code <https://github.com/harvard-edge/multilingual_kws>.
- Common Phone: <https://zenodo.org/records/5846137>, <https://huggingface.co/datasets/pklumpp/CommonPhoneDataset>, Klumpp et al. LREC 2022 <https://aclanthology.org/2022.lrec-1.81>.
- JRMeyer alignments: <https://github.com/JRMeyer/common-voice-forced-alignments>.
- FLEURS TextGrids: <https://huggingface.co/datasets/mahesh27/fleurs-textgrids>, <https://huggingface.co/datasets/mahesh27/fleurs-ipa>, <https://huggingface.co/mahesh27/mms-300m-ipa-fleurs>, <https://github.com/mahesh-ak/forced-aligner-metrics>; paper <https://aclanthology.org/2026.findings-emnlp.279/>. FLEURS: <https://huggingface.co/datasets/google/fleurs>.
- VoxPopuli: <https://huggingface.co/datasets/facebook/voxpopuli>, <https://github.com/facebookresearch/voxpopuli>; Granary <https://huggingface.co/datasets/nvidia/Granary>, <https://arxiv.org/html/2505.13404v1>.
- MLS: <https://huggingface.co/datasets/facebook/multilingual_librispeech>, Pratap et al. 2020 <https://arxiv.org/abs/2012.03411>; `ntt123/aligned_mls_eng`: <https://huggingface.co/datasets/ntt123/aligned_mls_eng>; unofficial bundle <https://huggingface.co/datasets/AAdonis/multilingual_audio_alignments>.
- Charsiu: <https://github.com/lingjzhu/charsiu> (`misc/data.md`), models <https://huggingface.co/charsiu>.
- MFA 3.0 and benchmark: McAuliffe et al. 2026 <https://arxiv.org/html/2606.18466v1>; MFA models <https://mfa-models.readthedocs.io/en/latest/acoustic/index.html>; MFA code <https://github.com/MontrealCorpusTools/Montreal-Forced-Aligner> (MIT).
- Zolkepli 2026, "Where Words Begin and End", arXiv: <https://arxiv.org/html/2610.17782v1>.
- MMS: `torchaudio.pipelines.MMS_FA` <https://docs.pytorch.org/audio/2.8/generated/torchaudio.pipelines.MMS_FA.html>, tutorial <https://docs.pytorch.org/audio/main/tutorials/forced_alignment_for_multilingual_data_tutorial.html>; language coverage <https://dl.fbaipublicfiles.com/mms/misc/language_coverage_mms.html>; `ctc-forced-aligner` <https://github.com/MahmoudAshraf97/ctc-forced-aligner>, weights <https://huggingface.co/MahmoudAshraf/mms-300m-1130-forced-aligner>; uroman <https://github.com/isi-nlp/uroman>.
- Qwen3-ForcedAligner: <https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B>; ACL 2026 paper <https://aclanthology.org/2026.acl-long.1174.pdf>.
- Omnilingual ASR: <https://github.com/facebookresearch/omnilingual-asr>, <https://arxiv.org/abs/2511.09690>.
- MWA: <https://github.com/MLSpeech/Multilingual-Word-Aligner> (CC BY-NC 4.0).
- Phoneme CTC model: <https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft>, Xu, Baevski and Auli 2021 <https://arxiv.org/abs/2109.11680>; espeak-ng <https://github.com/espeak-ng/espeak-ng> (GPL-3.0).
- FA-Bench (benchmark framework, not read in detail): <https://github.com/olewave/fa-bench>.
- Parakeet-TDT v3: <https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3>.
- Repo files read: `docs/project/notes/mfa-model-coverage.md`, `docs/project/notes/forced-alignment.md`, `docs/project/notes/datasets.md`, `docs/project/adr/0025-alignment-labelling.md`.
