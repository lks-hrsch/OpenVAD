# 0029: The Medium tier

Status: Proposed

## Context

Medium is the second of the nested tiers of [0018](0018-datasets.md): a superset of Small ([0028](0028-small-tier.md)) and a subset of Large and Big.
It is the second step of the owner's data-scaling study (owner, 2026-11-27): does the model gain from five times Small's data, by the loss under a one-cycle learning rate.
The facts and terms are those of [0028](0028-small-tier.md).

## Proposal

- Medium follows every rule of Small in [0028](0028-small-tier.md), with one change (owner, 2026-11-27): each language has 10 sample hours of train instead of 2.
- So validation and test each have 1.25 h per language, 12.5 h in all.
- The languages are Small's: the 46 with more than 10 kept hours.
- Every language of Small has enough audio for Medium in every split, so the same sources share the larger target and Small stays a subset of Medium, row for row.

### Size

These are the published figures, from the same plan as in [0028](0028-small-tier.md).
They leave out 21 of the plan's 191,130 Medium rows, which failed in construct (Common Voice 2, SWC 19); 4 of them are Small rows.

| | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Sample h | 459.7 | 57.3 | 57.3 | 574.3 |
| Kept h | 261.4 | 32.4 | 33.2 | 327.0 |
| Samples | 153,958 | 19,198 | 17,953 | 191,109 |

| Source | Sample h | Share | Kept h |
| --- | ---: | ---: | ---: |
| Common Voice | 364.7 | 63.5% | 193.8 |
| FLEURS | 126.6 | 22.0% | 61.9 |
| VoxPopuli | 32.2 | 5.6% | 32.2 |
| CallHome | 18.7 | 3.3% | 18.7 |
| MLS | 13.5 | 2.4% | 5.0 |
| LibriVAD `medium` | 12.5 | 2.2% | 12.5 |
| SWC | 6.2 | 1.1% | 2.8 |

Per language, sorted by kept hours in the pool:

| Code | Language | Train | Validation | Test | Sample h | Kept h | Sample h per source |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| en | English | 10.00 | 1.25 | 1.25 | 12.49 | 12.49 | LibriVAD 12.49 |
| ca | Catalan | 10.00 | 1.24 | 1.25 | 12.49 | 6.61 | CV 6.25, FLEURS 6.24 |
| de | German | 9.98 | 1.24 | 1.23 | 12.45 | 7.69 | VoxPopuli 2.08, CV 2.08, MLS 2.08, SWC 2.07, CallHome 2.07, FLEURS 2.07 |
| fr | French | 9.99 | 1.24 | 1.24 | 12.47 | 7.59 | MLS 3.12, CV 3.12, VoxPopuli 3.12, FLEURS 3.11 |
| rw | Kinyarwanda | 10.00 | 1.25 | 1.25 | 12.49 | 6.34 | CV 12.49 |
| be | Belarusian | 9.99 | 1.25 | 1.25 | 12.49 | 5.99 | FLEURS 6.25, CV 6.24 |
| es | Spanish | 10.00 | 1.25 | 1.25 | 12.49 | 9.43 | CallHome 6.25, CV 6.24 |
| eu | Basque | 10.00 | 1.25 | 1.25 | 12.49 | 6.36 | CV 12.49 |
| it | Italian | 9.99 | 1.24 | 1.24 | 12.47 | 5.48 | CV 4.16, MLS 4.16, FLEURS 4.15 |
| ja | Japanese | 9.99 | 1.22 | 1.25 | 12.46 | 8.40 | FLEURS 4.16, CV 4.16, CallHome 4.15 |
| ug | Uyghur | 10.00 | 1.25 | 1.25 | 12.50 | 6.16 | CV 12.50 |
| lg | Luganda | 10.00 | 1.24 | 1.25 | 12.48 | 6.43 | CV 6.25, FLEURS 6.23 |
| sw | Swahili | 10.00 | 1.24 | 1.24 | 12.48 | 6.00 | CV 6.25, FLEURS 6.23 |
| kab | Kabyle | 10.00 | 1.25 | 1.25 | 12.50 | 7.52 | CV 12.50 |
| yue | Cantonese | 10.00 | 1.25 | 1.25 | 12.50 | 6.94 | CV 12.50 |
| ru | Russian | 10.00 | 1.25 | 1.25 | 12.49 | 6.03 | CV 12.49 |
| pt | Portuguese | 9.99 | 1.24 | 1.24 | 12.47 | 5.87 | MLS 4.16, CV 4.16, FLEURS 4.15 |
| ka | Georgian | 9.99 | 1.25 | 1.25 | 12.49 | 6.18 | CV 6.25, FLEURS 6.24 |
| nl | Dutch | 9.92 | 1.25 | 1.25 | 12.41 | 8.28 | CV 4.16, VoxPopuli 4.16, SWC 4.09 |
| hu | Hungarian | 9.99 | 1.24 | 1.25 | 12.48 | 9.42 | CV 6.24, VoxPopuli 6.24 |
| pl | Polish | 9.99 | 1.25 | 1.24 | 12.48 | 6.36 | CV 6.24, FLEURS 6.23 |
| ba | Bashkir | 10.00 | 1.25 | 1.25 | 12.50 | 7.07 | CV 12.50 |
| th | Thai | 9.99 | 1.24 | 1.25 | 12.48 | 6.27 | CV 6.24, FLEURS 6.24 |
| ta | Tamil | 9.99 | 1.25 | 1.25 | 12.49 | 6.01 | CV 12.49 |
| cy | Welsh | 10.00 | 1.25 | 1.25 | 12.49 | 6.85 | CV 12.49 |
| cs | Czech | 10.00 | 1.25 | 1.25 | 12.49 | 8.55 | CV 4.16, FLEURS 4.16, VoxPopuli 4.16 |
| uk | Ukrainian | 9.99 | 1.24 | 1.25 | 12.48 | 6.10 | CV 6.24, FLEURS 6.24 |
| tr | Turkish | 9.99 | 1.25 | 1.25 | 12.48 | 6.81 | CV 6.25, FLEURS 6.23 |
| ro | Romanian | 10.00 | 1.25 | 1.24 | 12.49 | 9.47 | CV 6.25, VoxPopuli 6.24 |
| bn | Bengali | 10.00 | 1.25 | 1.25 | 12.50 | 6.24 | CV 12.50 |
| uz | Uzbek | 10.00 | 1.25 | 1.25 | 12.50 | 6.70 | CV 12.50 |
| kmr | Kurmanji Kurdish | 10.00 | 1.25 | 1.25 | 12.49 | 7.19 | CV 12.49 |
| et | Estonian | 9.99 | 1.24 | 1.25 | 12.48 | 6.76 | CV 5.27, FLEURS 5.26, VoxPopuli 1.95 |
| zh-TW | Mandarin (Taiwan) | 10.00 | 1.25 | 1.25 | 12.50 | 7.15 | CV 12.50 |
| hy | Armenian | 9.99 | 1.24 | 1.25 | 12.48 | 5.93 | CV 6.25, FLEURS 6.24 |
| mn | Mongolian | 10.00 | 1.25 | 1.25 | 12.50 | 6.08 | CV 12.50 |
| sv | Swedish | 10.00 | 1.24 | 1.24 | 12.49 | 6.49 | CV 6.25, FLEURS 6.24 |
| fi | Finnish | 9.99 | 1.24 | 1.24 | 12.48 | 8.45 | VoxPopuli 4.26, FLEURS 4.25, CV 3.98 |
| zh | Mandarin (mainland) | 9.99 | 1.24 | 1.24 | 12.48 | 9.50 | CallHome 6.24, FLEURS 6.24 |
| ky | Kyrgyz | 10.00 | 1.25 | 1.25 | 12.50 | 6.32 | CV 12.50 |
| tt | Tatar | 10.00 | 1.25 | 1.25 | 12.50 | 6.99 | CV 12.50 |
| sr | Serbian | 9.99 | 1.25 | 1.25 | 12.49 | 7.28 | FLEURS 6.74, CV 5.74 |
| vi | Vietnamese | 9.99 | 1.25 | 1.25 | 12.49 | 7.15 | FLEURS 6.82, CV 5.67 |
| el | Greek | 10.00 | 1.25 | 1.25 | 12.50 | 7.16 | CV 12.50 |
| ha | Hausa | 9.99 | 1.25 | 1.24 | 12.48 | 6.54 | FLEURS 6.86, CV 5.62 |
| bg | Bulgarian | 10.00 | 1.25 | 1.25 | 12.50 | 6.34 | CV 12.50 |

- Speaker diversity follows the selection rule as in Small: in every language, source and split, either every speaker of the plan is selected for Medium or every selected speaker has exactly one row.
  In the published Medium, the failed rows break this in none of those cells.
- Medium has 67,898 speakers, counted as in Small, Small's 23,091 among them.
- Every language and split reaches at least 97% of its target (lowest: Japanese validation, 1.22 h).

## Consequences

- Medium is about five times Small.
- An epoch of Medium train (459.7 sample h) takes about 2 minutes by estimate (about 1,000 to 1,200 sample h per 5 minutes, bound by reading from the share).
- As-is rows are 11.0% of Medium's sample hours, shared per language as in Small; Estonian's VoxPopuli runs out at 1.95 h, so its Medium is 16% as-is.
- Medium uses 2.0% of the pool's kept hours: Common Voice Catalan alone has 1,969 kept h, of which Medium takes 3.3.

## Deferred

- Large: its size per language and whether the languages under 10 kept h enter it.

## References

- [0017](0017-experiment-budget.md), [0018](0018-datasets.md), [0028](0028-small-tier.md).
