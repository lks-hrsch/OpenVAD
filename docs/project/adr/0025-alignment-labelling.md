# 0025: Alignment labelling

Status: Accepted (2026-11-18)

## Context

Most training speech has transcripts but no timings, so its frame labels come from forced alignment.
[0022](0022-frame-labels.md) says what counts as speech, and the [spec](../spec/dataset-construction.md#labels) says which label source each dataset uses; this record says how forced-alignment labels are made and checked.
The aligner facts behind it, including models per language, accuracy and licences, are in [`docs/project/notes/forced-alignment.md`](../notes/forced-alignment.md).

## Decision

### Aligner

- Word alignments come from the Montreal Forced Aligner (MFA) with pretrained acoustic models, dictionaries and grapheme-to-phoneme (G2P) models, one per language (owner, 2026-11-03); we do not train our own aligners, except for Catalan, which has no usable model: its acoustic model is trained with MFA on Common Voice train-split speakers only (owner, 2026-11-17 and 2026-11-20; [forced-alignment notes](../notes/forced-alignment.md#catalan-self-trained-model-owner-2026-11-20)).
- Some of these models were trained partly on NC data or on GlobalPhone. They are labelling tools and are not shipped ([0024](0024-training-data-licence-policy.md)).
- The labelling runs when the dataset generator needs it, in batches of clips taken in rank order per speaker, one MFA run per batch, so each speaker's clips stay together for fMLLR. Audio is read from a temporary local copy on the workstation ([0024](0024-training-data-licence-policy.md)).
- MFA is the latest release, v3.4.4, built from source from submodules (owner, 2026-11-06):
  - `tools/montreal-forced-aligner` is a git submodule pinned to that tag, never `main`, which is heading to 4.0 and removes the tokenisers;
  - `tools/kaldi` is a git submodule at a pinned commit, compiled as shared libraries into `tools/kaldi/dist` by `just build-mfa`;
  - the editable MFA, `kalpy-kaldi` built against `KALDI_ROOT`, and the packages MFA needs live in the separate uv project `tools/mfa`, not in the root workspace, so `just setup` and `uv sync` work without the submodules (an editable path source on a submodule that is not checked out breaks `uv sync`); `just mfa <args>` runs it;
  - `initdb` and `pg_ctl` come from a PostgreSQL server with pgvector, a documented requirement; the other build requirements, the pinned versions and the licences are in `tools/README.md`.
- A new MFA version applies to new batches only (owner, 2026-11-17).
- If a change breaks the build, the fallback is conda-forge `kaldi` as `KALDI_ROOT` only, which needs a note to the owner.
- Which model labels which language follows the recommendation in [`docs/project/notes/forced-alignment.md`](../notes/forced-alignment.md#which-aligner-for-which-language).
- Ready-made TextGrids (owner, 2026-11-21): MFA labels every language, and no ready-made TextGrid (VoxCommunis, FLEURS) becomes a label unless it is hand labelled or more accurate than our MFA output. VoxCommunis is neither: on the 99 hand-labelled Common Voice clips it differs from ours by -0.03 points of frame agreement (95% interval -0.20 to +0.13), and on 34 languages it agrees with our labels on 99.27% of the frames; the one flagged outlier, Armenian, is an artefact of its grids, where ours is the better label. Figures and cause: [forced-alignment notes](../notes/forced-alignment.md#ready-made-textgrids-owner-ruling-2026-11-21).
- Kazakh has `kazakh_cv` 2.0.0 (`acoustic/kazakh/cv/v2.0.0` in `MontrealCorpusTools/mfa-models`, checked 2026-11-04).
- Japanese and Mandarin transcripts need word segmentation before alignment; they use the MFA tokenisers. A clip whose transcript has a digit is not sent to MFA and is dropped as `numeral` (owner, 2026-11-13), because MFA labels each digit word `<unk>`, one `spn` phone as long as the whole spoken number, so the fixed phone rule would drop most such clips and the labels would be guesses. Like a clip without a transcript or one that does not decode, it is dropped before MFA and counts toward neither rate of the quality bar below.
- One committed table, `dataset/mfa_models.tsv`, holds language, acoustic model, dictionary and G2P model, each with the release version to download, plus a note and a `status` (`downloaded`, `listed` or `external`), following the note. `external` (owner, 2026-11-10) is a model chosen but hosted outside mfa-models, on Hugging Face: no script fetches it, it is placed by hand under `models/mfa/<kind>/<name>/<release>/`, and `align` names every missing one before it aligns anything.
- A language with an acoustic model but no lexicon gets a rule-based lexicon from Epitran (owner, 2026-11-06). If it fails the quality bar, the failure rule below applies.
- The model cards list corpora, not splits, so the aligners may have seen Common Voice and MLS dev and test audio. They only produce labels; the labels on those pools may be a little more accurate than on train.

### Drop rules

The rules below are confirmed as written (owner, 2026-11-06).
Per language and source, a clip is dropped if:

- its alignment fails or needs a wider beam;
- its per-utterance log-likelihood is in the bottom 5%;
- a word lasts over 1.5 s or a phone over 0.5 s;
- its speaking rate is more than three median absolute deviations from the median, the deviation scaled by 1.4826 so that three of them are 3 sigma of a normal population (an unscaled one drops 4.3% of a clean population);
- its first word starts in the first 20 ms;
- speech covers less than 20% of it.

Speech Commands is exempt from the speaking-rate and first-20-ms rules (owner, 2026-11-06).
VoxPopuli is exempt from the first-20-ms rule only, not from the speaking-rate rule (owner, 2026-11-13).
Rationale: a VoxPopuli clip starts exactly at the upstream VAD onset (the first `vad` interval equals `start_time` in every row of the annotation tables), so it has no leading silence and MFA puts the first word at 0 ms, where speech really starts in most clips (15 of 20 decoded drops). Alternatives not taken: padding the clips with session audio (that audio is untranscribed, and the [spec](../spec/dataset-construction.md#sample-cutting) pads Common Voice, FLEURS, MLS and SWC but not VoxPopuli), taking the upstream `vad` column as labels (those are machine labels), and dropping VoxPopuli.
Drop thresholds are frozen per language and source, so later batches cannot change earlier decisions. They are fitted on a calibration batch, not on the first batch, because rank order puts the most prolific speaker first: clips in rank order, at most 10 per speaker, up to 1000 clips, whose alignments are discarded. Only calibration clips that pass the fixed rules (wider beam, word and phone length, coverage, first 20 ms) are fitted on and counted. A language with fewer than 50 of them is not aligned.
Out-of-vocabulary words use a G2P model where one exists (`--g2p_model_path` of `mfa align`; MFA 3.4.3 and 3.4.4 have `--use_g2p` only on `align_hf`, `align_one` and `adapt`).
A word that the shipped lexicon or dictionary lacks goes to one fallback (owner, 2026-11-20): Epitran for Bengali, Kyrgyz, Uzbek, Mongolian, Tamil and Italian (share of out-of-vocabulary tokens whose phones fit the model: bn 94.7%, ky 98.1%, uz 97.1%, mn 99.1%, ta 95.3%, it 86.5%) and for Catalan, Dutch and Kinyarwanda, and otherwise, for a word-level lexicon, a G2P model trained once per language with `mfa train_g2p` on the shipped lexicon alone, except for Belarusian, Kabyle and Kazakh below.
Cantonese, whose lexicon is character-level, has none, so a character it lacks becomes `spn`; Belarusian, Kabyle and Kazakh have a word-level lexicon, no Epitran code and no G2P model, so a word their lexicon lacks becomes `spn` too; an official row keeps the G2P of its release, and XPF is not used.
Dutch has the VoxCommunis lexicon `nl_epi_lexicon17` and Epitran `nld-Latn` for the words it lacks (owner, 2026-11-13); a word with no pronunciation at all becomes `spn`.

### Quality bar and hand check

Two checks cover the labels (owner, 2026-11-06):

- Automatic bar per language: the alignment failure rate (thresholds below).
- Hand check: 200 clips are labelled by hand in Praat, 25 per language, sampled across the alignment-score quantiles: h0001 to h0075 cover German, English and Italian, h0076 to h0200 Spanish, French, Japanese, Dutch and Polish, with no Catalan clip among them. The plain draw of `handcheck-sample` defaults to English, German, Italian and Catalan, 25 clips each, less the languages a configuration holds out, and `--languages` names others; Catalan is also a newly aligned language (below). 25 more VoxPopuli clips whose first word starts at 0 ms are labelled in addition to the 200 (not drawn yet; pooled over the languages and drawn from the (source, language) pairs the plans keep, not from those they drop), to check that speech starts at frame 0 in the clips the onset exemption keeps. They are scored like the other clips and count toward their language's figure; the owner reviews the onset exemption on their reported onsets and offsets (owner, 2026-11-18). Each clip gets one TextGrid tier with speech intervals, labelled without seeing the MFA output.
- Hand labels (owner, 2026-11-20): every hand label lives in one store on the share, `datasets/manual/`, whichever build the clip came from, with one directory per labeller. A labeller's name is a code of three capital letters: the first letter of the first name and the first two letters of the last name (the owner is LHI). Only the owner adds a labeller and hands clips over. Clip names are four digits, `h0001` to `h9999`, each used once across builds. The MFA output of a build stays under `work/`, out of the store, so the labellers stay blind. The layout is in the dataset construction spec.
- Reported: frame agreement on the 10 ms grid and the share of onsets and offsets within 20 ms and 50 ms.
- Newly aligned languages (owner, 2026-11-20): every language first aligned after 2026-11-20 gets a hand-check sample of its own, 10 clips numbered from h0226, Italian and Catalan among them. No list of these languages is kept apart: each is a row of the model table. A language is drawn once its alignment has finished, by the same stratified, seeded draw over its aligned clips as above, in the `full` build; the draw command requires the list of languages, so the operator names each language once its alignment has finished (a source that finishes before another does not make a language finished) and draws as languages finish, and each draw takes the first free names from h0226 on and leaves the clips and labels already in the store alone. The draw refuses a language that already has a sample for the build. The clips are labelled blind in Praat and scored like the others, and each such language must reach at least 90% frame agreement; one below goes to the owner, as above. With 10 clips the figure is coarse: it flags a language whose labels are clearly off, and it does not measure its accuracy.
- Pass criterion (owner, 2026-11-18): the hand check scores the hand-labelled clips against the MFA output of the `full` build, the align run that Small and Medium use, and that score is the label quality of the tiers (owner, 2026-12-01). `handcheck-score` scores every clip of the store that has a row in the words tables of that build, including a clip of a (source, language) pair that has a table and that the plans drop. A clip without a row, because its language or pair is held out or a drop rule removed it, is not scored and is counted as left out, by language. A language passes when its frame agreement is at least 90%. Frame agreement compares the owner's tier with the MFA word intervals, both after the gap rule with the configuration's G (200 ms) and rasterised on the 10 ms grid, masked frames left out. A language below 90% goes to the owner, who decides whether it is kept, dropped or re-aligned. The agreement pooled over the scored clips is reported without a threshold. This is the only pass criterion of the hand check.
- Several labellers (owner, 2026-11-20): coverage grows by adding labellers. Where several labelled a clip, the label scored is the frame-wise majority of their speech masks on the 10 ms grid, each mask taken after the gap rule with G: a frame is speech when at least half of the labellers marked it, that is when the mean of their masks is at least 0.5, so a tie is speech. The gap rule with G is applied once more to the runs of the majority mask (it can hold a gap shorter than G that no labeller had, owner, 2026-11-20), and the frames scored and the onsets and offsets of such a clip are those of the result. A clip with one labeller is scored on that labeller's label. A labeller whose TextGrid has no interval text has not labelled the clip and does not count; a `none` clip counts as a labeller who marked every frame silence. The pass criterion above is applied to the label scored. Each labeller is also scored alone against MFA, and the inter-annotator frame agreement, the agreement between each pair of labellers on the clips that two or more labelled, over the same unmasked frames and pooled over pairs and clips, is reported; neither has a pass criterion.
- Onsets and offsets, the starts and ends of the speech runs after the gap rule on both sides, are reported only, with no pass criterion. An onset or offset with no partner on the other side within 50 ms counts as a miss and is printed for review. A miss counts in the reported shares of onsets and offsets within 20 ms and within 50 ms, which are over the boundaries of both sides, so an unmatched boundary lowers them.
- No-speech clips (owner, 2026-11-18): any non-blank interval text other than `none` marks speech. A clip the owner hears no speech in gets one interval over the whole clip with the text `none`. A `none` clip scores as labelled silence, compared frame by frame, so MFA speech in it counts as disagreement. A TextGrid with no interval text at all is a clip not yet labelled and is left out of every total.
- Failure rule: a language that fails the automatic bar is dropped and recorded automatically, whatever its pool (owner, 2026-11-21). A language below the hand-check criterion always goes to the owner.
- Thresholds (owner, 2026-11-27): a language fails in a source when more than 1% of the clips sent to MFA fail alignment ([0018](0018-datasets.md#terms)). The fixed rules still drop every clip that breaks one, and the drop share is reported as a figure, but no language fails for it (owner, 2026-11-21). The build configuration carries the failure-rate bar, and the manifest records it.
- Holds of the full build (owner, 2026-11-21): Abkhaz is left out of every source by owner ruling, and six pairs of source and language are held out of their source, each for a failure rate over the 1% bar: VoxPopuli Italian and FLEURS Bulgarian, Bengali, Welsh, Hungarian and Cantonese. A failing pair is excluded unless ready-made TextGrids of proven high quality exist for it; none qualifies. [0018](0018-datasets.md#speech-sources) lists the held pairs and the other pairs over the bar, with their failure rates, and [the spec](../spec/dataset-construction.md) describes the mechanism (`held_out_pairs`).
- A held-out language is not aligned or planned, but its clips still donate talkers (owner, 2026-11-10).
- Languages with an `external` or substitute model:
  - Kinyarwanda: `rw_epi_acoustic17` with an Epitran `kin-Latn` lexicon, `external` (owner, 2026-11-10).
  - Belarusian: `be_xpf_acoustic17` with its shipped lexicon, `external` (owner, 2026-11-10).
  - Kabyle: `kab_vxc_acoustic20` with its shipped lexicon `kab_vxc_lexicon20`, `external` (owner, 2026-11-13).
  - Dutch: the VoxCommunis `nl_epi_acoustic16` with `nl_epi_lexicon17` (owner, 2026-11-13).
  - Italian: `it_vxc_acoustic17` with `lexicons/italian.dict` (owner, 2026-11-20).
  - Catalan: `ca_openvad`, the model OpenVAD trains (owner, 2026-11-20). It passes the bar on a sample of up to 3,600 clips per source: failure rate 0.08% in Common Voice and 0.03% in FLEURS, drop share 1.31% and 2.78%.
  - The official `bulgarian_mfa`, `czech_mfa` and `ukrainian_mfa`; `serbocroatian_mfa` with the Latin G2P `serbocroatian_croatian_mfa` for Croatian and Bosnian and the Cyrillic `serbocroatian_serbian_mfa` for Serbian; `mandarin_mfa` with the `mandarin_taiwan_mfa` dictionary and G2P for Taiwan Mandarin; the HKCantonese `acoustic_model_cv19_v3` with its character-level lexicon for Cantonese; and the VoxCommunis model and lexicon of the research for every other language (owner, 2026-11-20).
- The VoxCommunis coverage is checked model by model, per language (owner, 2026-11-22): every row of `dataset/mfa_models.tsv` names a model. The table and its notes are in `dataset/mfa_models.tsv`, the research in [`docs/project/notes/mfa-model-coverage.md`](../notes/mfa-model-coverage.md).
- Whether labels made with the official models, trained on GlobalPhone and, for Czech and Mandarin, on CC BY-NC-ND corpora, may be released is the open question of [0024](0024-training-data-licence-policy.md).

The published MFA results are phone boundary errors on other corpora, so they do not replace this check on noisy crowd-sourced clips.

## Consequences

- Praat is under the GNU General Public License. It is a tool only and never part of the release.
- There is no per-language quota, so the thesis claims no hand-checked accuracy per language beyond the eight languages of h0001 to h0200 (25 labelled clips each) and, coarsely, the newly aligned languages (10 clips each, owner, 2026-11-20). Alignment failure rates, computed automatically per language, flag languages for a closer look.

## Open questions

- The 1.4826 scaling of the speaking-rate deviation is the owner's to confirm.
- Is the legacy `acoustic/arabic.zip` in `mfa-models` usable? [0018](0018-datasets.md#languages) leaves Arabic out as a language without an MFA model; the note reports the archive as unverified ([`docs/project/notes/forced-alignment.md`](../notes/forced-alignment.md)).

## Deferred

- A 500-clip hand check (125 clips each for English, German, other `*_mfa` languages and other `*_cv` languages, with about 20% double-labelled to measure agreement between labellers); the word tables keep what its sampling needs.
