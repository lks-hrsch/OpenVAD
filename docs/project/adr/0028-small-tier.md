# 0028: The Small tier

Status: Proposed

## Context

Small is the first of the nested tiers of [0018](0018-datasets.md).
It has to be small, not dominated by English, and to include the small languages.
[0017](0017-experiment-budget.md) uses it to compare architectures and to find hyperparameters.
It is the first step of the owner's data-scaling study over the tiers, by the loss under a one-cycle learning rate (owner, 2026-11-27).
This record fixes how Small is chosen.

Facts the rules rest on:

- The pool is that of [0018](0018-datasets.md): 16,741.8 kept h, 31,189.0 sample h, 52 languages.
- The tier selection (plan config `ddb76c7e`) holds no Big rows, so the pool figures in this record and in [0029](0029-medium-tier.md), and the order of their language tables, are those of the pool of [0018](0018-datasets.md) ([language table](../notes/datasets.md#language-table)).
- 46 languages have more than 10 kept h; Korean (8.2), Croatian (5.6), Upper Sorbian (3.0), Chuvash (2.7), Guarani (2.5) and Kazakh (0.5) have less.
- Every plan row already has its split from the per-language 80/10/10 re-split of [0018](0018-datasets.md#splits), and its sample length, which depends only on its clip (`draw_sample` in `dataset/plan.py`). So a tier can be chosen from plan rows alone, before any audio exists.
- Augmented sources (Common Voice, MLS, FLEURS, SWC) give about two sample hours per kept hour; as-is sources (VoxPopuli, CallHome, AMI, Speech Commands, VOiCES, LibriVAD) give one.

## Proposal

### Terms

- **Kept hours** and **sample hours** as in [0018](0018-datasets.md). Every hour in this record is a sample hour unless it says kept.
- **As-is sources** and **augmented sources** as in the facts above.

### Languages

- Small takes every language with more than 10 kept hours in the pool, over all splits and sources (owner, 2026-11-27): 46 languages, English to Bulgarian in the [language table](../notes/datasets.md#language-table).
- The other six languages are in Big only.

### Size per language

- Each language has 2 sample hours of train (owner, 2026-11-27).
- Validation and test each have an eighth of that, 0.25 h, so each language's Small is 80/10/10 and 2.5 h in all (owner, 2026-11-27).
- Each split is taken from that split of the plan, so Small's validation and test are subsets of the pool's.

### Sources within a language

- A language's target in a split is shared over its sources in that split, as evenly as they allow: with Common Voice and FLEURS, about 50:50 (owner, 2026-11-27). With a third source (MLS for Italian and Portuguese) this record reads that as thirds.
- A source with less than its share goes in whole, and the rest of the target is shared again over the other sources (owner, 2026-11-27).
- As-is sources share like the augmented ones and do not fill the target first (owner, 2026-11-27). Filling first would leave eleven languages with no Common Voice, MLS, SWC or FLEURS speech.
- English is the exception: it takes LibriVAD `medium` only, its train rows for train, its validation rows (from `dev-clean`) for validation and its test rows (from `test-clean`) for test (owner, 2026-11-27). No tier takes LibriVAD `small` ([0018](0018-datasets.md#sources-and-treatment)).

### Selection of rows

- The unit is a plan row (a sample), not a source clip. CallHome calls and SWC articles average about 9 minutes, so whole clips cannot meet a 0.25 h target.
- Small is as speaker-diverse as its hours allow (owner, 2026-11-27).
- Within a language, source and split, rows are taken round-robin over speakers: each round takes one row of each speaker, speakers in the order of their first row's rank, so no speaker gets a second row before every speaker has one. FLEURS has no speaker IDs, so each of its clips counts as its own speaker, as does a VoxPopuli clip without a speaker ID; a CallHome speaker is a call.
- Within a speaker, rows rotate over the speaker's utterances before any utterance repeats: a LibriVAD utterance is mixed with many noises, and an MLS, SWC, CallHome or AMI clip is cut into several samples. The unit is the LibriSpeech utterance for LibriVAD and the source clip otherwise, each taken in `rank` order.
- Selection stops before the first row that would pass the source's share, as `apply_cap_rank` does, and a share it leaves unused is not passed on.
- The selection needs only the plan rows, so it is deterministic and needs no audio.

### Nesting

- Small is a subset of Medium in every split, row for row, and so of every larger tier.
- This follows from the rules: a larger target never gives a source a smaller share, and each source's rows are a prefix of one fixed order.
- A row carries the flags `in_small` and `in_medium`, and every row is in Big.
- Under one plan, a larger tier only adds rows and shards: it adds audio to what Small has built and recomputes nothing.
  A change of plan or config rebuilds every shard, so defining Large later rebuilds Small and Medium (owner, 2026-11-27).

### Size

These are the published figures (plan config `ddb76c7e`, `tiers_sha256` `3934fe49`).
They leave out 4 of the plan's 38,473 Small rows, which failed in construct (Common Voice 1, SWC 3).

| | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Sample h | 91.8 | 11.3 | 11.3 | 114.4 |
| Kept h | 52.6 | 6.4 | 6.6 | 65.6 |
| Samples | 30,948 | 3,842 | 3,679 | 38,469 |

| Source | Sample h | Share | Kept h |
| --- | ---: | ---: | ---: |
| Common Voice | 72.7 | 63.6% | 38.9 |
| FLEURS | 24.8 | 21.6% | 12.2 |
| VoxPopuli | 6.8 | 6.0% | 6.8 |
| CallHome | 3.7 | 3.2% | 3.7 |
| MLS | 2.7 | 2.3% | 1.0 |
| LibriVAD `medium` | 2.5 | 2.2% | 2.5 |
| SWC | 1.2 | 1.1% | 0.5 |

Per language, sorted by kept hours in the pool:

| Code | Language | Train | Validation | Test | Sample h | Kept h | Sample h per source |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| en | English | 2.00 | 0.25 | 0.25 | 2.49 | 2.49 | LibriVAD 2.49 |
| ca | Catalan | 2.00 | 0.25 | 0.23 | 2.48 | 1.29 | CV 1.24, FLEURS 1.23 |
| de | German | 1.97 | 0.24 | 0.24 | 2.45 | 1.51 | VoxPopuli 0.41, MLS 0.41, CV 0.41, SWC 0.41, FLEURS 0.40, CallHome 0.40 |
| fr | French | 1.99 | 0.24 | 0.25 | 2.48 | 1.51 | VoxPopuli 0.62, FLEURS 0.62, CV 0.62, MLS 0.62 |
| rw | Kinyarwanda | 2.00 | 0.25 | 0.25 | 2.50 | 1.27 | CV 2.50 |
| be | Belarusian | 2.00 | 0.25 | 0.25 | 2.49 | 1.19 | CV 1.25, FLEURS 1.24 |
| es | Spanish | 2.00 | 0.24 | 0.24 | 2.48 | 1.86 | CV 1.24, CallHome 1.24 |
| eu | Basque | 2.00 | 0.25 | 0.25 | 2.50 | 1.26 | CV 2.50 |
| it | Italian | 2.00 | 0.24 | 0.24 | 2.48 | 1.08 | MLS 0.83, CV 0.83, FLEURS 0.82 |
| ja | Japanese | 1.99 | 0.24 | 0.24 | 2.47 | 1.67 | CV 0.83, FLEURS 0.83, CallHome 0.82 |
| ug | Uyghur | 2.00 | 0.25 | 0.25 | 2.49 | 1.22 | CV 2.49 |
| lg | Luganda | 1.99 | 0.25 | 0.24 | 2.48 | 1.27 | CV 1.24, FLEURS 1.24 |
| sw | Swahili | 2.00 | 0.24 | 0.24 | 2.49 | 1.20 | CV 1.25, FLEURS 1.24 |
| kab | Kabyle | 2.00 | 0.25 | 0.25 | 2.50 | 1.52 | CV 2.50 |
| yue | Cantonese | 2.00 | 0.25 | 0.25 | 2.50 | 1.42 | CV 2.50 |
| ru | Russian | 2.00 | 0.25 | 0.25 | 2.50 | 1.20 | CV 2.50 |
| pt | Portuguese | 1.99 | 0.24 | 0.25 | 2.48 | 1.15 | CV 0.83, MLS 0.83, FLEURS 0.82 |
| ka | Georgian | 1.99 | 0.24 | 0.25 | 2.48 | 1.20 | CV 1.25, FLEURS 1.24 |
| nl | Dutch | 1.99 | 0.25 | 0.24 | 2.48 | 1.63 | CV 0.83, VoxPopuli 0.83, SWC 0.82 |
| hu | Hungarian | 2.00 | 0.25 | 0.24 | 2.49 | 1.87 | VoxPopuli 1.24, CV 1.24 |
| pl | Polish | 1.99 | 0.24 | 0.24 | 2.48 | 1.27 | CV 1.24, FLEURS 1.24 |
| ba | Bashkir | 2.00 | 0.25 | 0.25 | 2.49 | 1.39 | CV 2.49 |
| th | Thai | 1.99 | 0.24 | 0.24 | 2.48 | 1.24 | CV 1.24, FLEURS 1.23 |
| ta | Tamil | 2.00 | 0.25 | 0.25 | 2.49 | 1.25 | CV 2.49 |
| cy | Welsh | 2.00 | 0.25 | 0.25 | 2.50 | 1.38 | CV 2.50 |
| cs | Czech | 1.99 | 0.24 | 0.24 | 2.47 | 1.72 | CV 0.83, VoxPopuli 0.83, FLEURS 0.82 |
| uk | Ukrainian | 2.00 | 0.24 | 0.24 | 2.49 | 1.22 | CV 1.25, FLEURS 1.24 |
| tr | Turkish | 2.00 | 0.24 | 0.24 | 2.49 | 1.37 | FLEURS 1.24, CV 1.24 |
| ro | Romanian | 2.00 | 0.25 | 0.25 | 2.49 | 1.91 | CV 1.25, VoxPopuli 1.24 |
| bn | Bengali | 2.00 | 0.25 | 0.25 | 2.49 | 1.24 | CV 2.49 |
| uz | Uzbek | 2.00 | 0.25 | 0.25 | 2.49 | 1.34 | CV 2.49 |
| kmr | Kurmanji Kurdish | 2.00 | 0.25 | 0.25 | 2.50 | 1.43 | CV 2.50 |
| et | Estonian | 1.99 | 0.24 | 0.24 | 2.47 | 1.58 | VoxPopuli 0.83, CV 0.83, FLEURS 0.81 |
| zh-TW | Mandarin (Taiwan) | 2.00 | 0.25 | 0.25 | 2.50 | 1.43 | CV 2.50 |
| hy | Armenian | 1.99 | 0.25 | 0.25 | 2.48 | 1.19 | CV 1.25, FLEURS 1.24 |
| mn | Mongolian | 2.00 | 0.25 | 0.25 | 2.50 | 1.21 | CV 2.50 |
| sv | Swedish | 2.00 | 0.25 | 0.24 | 2.49 | 1.29 | CV 1.25, FLEURS 1.24 |
| fi | Finnish | 2.00 | 0.24 | 0.24 | 2.48 | 1.68 | CV 0.83, VoxPopuli 0.83, FLEURS 0.82 |
| zh | Mandarin (mainland) | 2.00 | 0.25 | 0.24 | 2.49 | 1.90 | FLEURS 1.25, CallHome 1.24 |
| ky | Kyrgyz | 2.00 | 0.25 | 0.25 | 2.50 | 1.27 | CV 2.50 |
| tt | Tatar | 2.00 | 0.25 | 0.25 | 2.49 | 1.40 | CV 2.49 |
| sr | Serbian | 2.00 | 0.24 | 0.25 | 2.49 | 1.51 | FLEURS 1.25, CV 1.24 |
| vi | Vietnamese | 2.00 | 0.25 | 0.25 | 2.49 | 1.46 | FLEURS 1.32, CV 1.17 |
| el | Greek | 2.00 | 0.25 | 0.25 | 2.50 | 1.48 | CV 2.50 |
| ha | Hausa | 2.00 | 0.25 | 0.25 | 2.49 | 1.33 | FLEURS 1.37, CV 1.12 |
| bg | Bulgarian | 2.00 | 0.25 | 0.25 | 2.49 | 1.30 | CV 2.49 |

- By the selection rule, in every language, source and split either every speaker of the plan is selected for Small or every selected speaker has exactly one row, and no speaker repeats an utterance while it has an unused one.
  In the published Small, the failed rows break the first property in one of those cells (Common Voice Bashkir validation holds 69 of its 70 speakers).
- Small has 23,091 speakers, counted per language, source and split and summed (FLEURS clips, VoxPopuli clips without a speaker ID and CallHome calls counted as speakers).
- Every language and split reaches at least 93% of its target (lowest: Catalan test, 0.23 h); the gaps are the last row that would have passed a share and the failed rows.
- AMI, VOiCES and Speech Commands have no row in Small, because they are English only. SWC is in Small for German and Dutch.
- The planned figures per tier, language, source and split (rows, speakers, and kept, sample, quota and target hours) are in `plan/tiers.json` of the build's work directory (not in the repository), for Small and Medium.

## Consequences

- Small has 46 languages at 2.5 h each, so no language is more than 2.2% of it; English is 2.2%, against 22.0% of the pool's sample hours.
- An epoch of Small train (91.8 sample h) takes an estimated well under a minute, at about 1,000 to 1,200 sample h per 5 minutes, bound by reading from the share.
- As-is rows are 11.4% of Small's sample hours. A language's as-is share follows its number of sources: half for Spanish and Mandarin (CallHome) and Hungarian and Romanian (VoxPopuli), a third for German, Dutch, Czech, Finnish, Estonian and Japanese, a quarter for French. English is LibriVAD only by its own rule.
- English is LibriVAD only, so meeting speech (AMI), far-field re-recordings (VOiCES), keywords (Speech Commands) and English Common Voice are not in Small.
- Small's validation and test are 0.25 h per language, so a threshold or checkpoint chosen on Small's validation is chosen on about 11 h.
- Small's test is a subset of the pool's test, and English's is a part of LibriVAD `medium` test, which is also a benchmark ([0020](0020-evaluation-benchmarks.md)).

## References

- [0017](0017-experiment-budget.md), [0018](0018-datasets.md), [0020](0020-evaluation-benchmarks.md), [0025](0025-alignment-labelling.md), [0029](0029-medium-tier.md).
