# 0024: Training data licence policy

Status: Accepted (2026-11-03)

## Context

Public speech and noise corpora come under many licences: CC0, CC BY, non-commercial (NC), ShareAlike (SA), NoDerivatives (ND), GFDL-only, or none at all.
The project needs one rule for what may be trained on, what is recorded, and where copies of the data may live.

## Decision

1. The licence of a training dataset does not restrict its use for training.
   NC, SA, ND, GFDL-only and unlicensed audio may all be used.
   - Basis: the owner's decision. The reasoning given was that the weights of a VAD do not reveal its training data.
   - This is not a finding of the university legal office, and this record claims nothing beyond the owner's decision and that reasoning.
2. These rules hold:
   - Public data only: anyone can obtain it, and it needs no paid licence (no Linguistic Data Consortium or European Language Resources Association corpora). Free account gates and accepted terms count as public, as long as access needs neither payment nor individual approval (owner, 2026-11-04).
   - Datasets and third-party weights are never redistributed; scripts fetch the data (owner, 2026-11-04). The alignment timings of decision 7 are the one exception (owner, 2026-11-18). OpenVAD's own weights are published ([0004](0004-project-scope.md)) under the Mozilla Public License 2.0 ([0027](0027-project-licence.md)) (owner, 2026-11-06).
   - Reproducibility is the claim of the thesis, not licence purity.
   - Labelling tools under an NC licence are acceptable; they are not shipped. MFA models trained partly on GlobalPhone (European Language Resources Association) are labelling tools, not training data, so the public-data rule does not exclude them ([0025](0025-alignment-labelling.md)).
3. Every manifest records the licence of each source, and per file where it varies.
   The release notes list, per source the weights saw, its licence and any terms of use accepted to obtain it (the Hugging Face gate on `talkbank/callhome`, the TalkBank ground rules, the Mozilla Data Collective terms), so anyone who deploys them can judge for themselves.
   On the Mozilla Data Collective, a Claude Code subagent ticked the agreement of 39 Common Voice locales at the owner's request (2026-11-04); 10 were accepted before that, and the owner accepted Korean, Vietnamese, Kazakh and Hausa by hand.
   This is metadata, not a filter.
4. One model, no licence variants.
   A second model variant by licence was considered and not taken.
5. Benchmark data never enters training, whatever its licence:
   - AVA-Speech;
   - Fearless Steps, all splits;
   - the Picovoice voice-activity-benchmark;
   - Simsamu;
   - the LibriVAD `medium` test split;
   - the LibriVAD `small` test split (owner, 2026-11-04);
   - every test pool of [0020](0020-evaluation-benchmarks.md).

   Dev pools are not trained on either.
   A speaker is identified by dataset, language and speaker ID (owner, 2026-11-18), the rule of [0018](0018-datasets.md#speaker-identity). The same ID in another dataset or language is another speaker and is not benchmark data, except that datasets derived from one corpus (LibriSpeech, LibriVAD, VOiCES, the Picovoice benchmark) count as one dataset: MLS Portuguese reader 2961 shares its ID with a LibriSpeech `test-clean` reader and MLS Italian reader 8842 with a `dev-clean` reader; neither is excluded. The thesis and the release name these two cross-language benchmark readers.
   The LibriVAD `medium` validation and test splits sit in the validation and test files of the dataset (owner, 2026-11-06). They still never train, and the dataset code raises if they are read outside validation and test.
6. Every training dataset and anything rendered from them stay on the owner's network share (owner, 2026-11-04).
   - The workstation may read them over the mount and hold temporary local copies for rendering and training.
   - Copies anywhere else, including the TU Dresden HPC and the company cluster, need a new decision by the owner.
   - The permissions on the share stay as they are.
   - The alignment timings of decision 7 leave the share for a public Hugging Face dataset repository (owner, 2026-11-18, 2026-11-25).
7. The forced-alignment timings are published, timings only (owner, 2026-11-18).
   - Published: the word tables (`clip_id`, `kind`, `speech_ms`, `mask_ms`, `metrics`, `provenance`), the dropped tables, `rules.json`, `state.json` and the align manifests of Common Voice, MLS, FLEURS, VoxPopuli and Speech Commands.
   - They go to a public Hugging Face dataset repository once the alignment is complete (owner, 2026-11-25), not to Zenodo and not into the GitHub repository: at 1.5 GB they break the repository's no-data rule, and Git LFS on GitHub Pro has 10 GiB of bandwidth a month. The Hugging Face copy is the canonical one, cited by its commit hash; the GitHub repository carries only the link, that commit hash and `words/release.json`. The tables are frozen by a SHA-256 per file in `words/release.json`, written by the stage `align-release`. `plan` records the digest it read and, once `BuildConfig.alignment_release` names the release hash, refuses any changed, missing or extra table. The dropped tables are the per-batch ones; `dropped.parquet` is derived and not released.
   - Not published: `lexicon.dict`, anything of the sources used as is, the plan and the audio.
   - The timings come from MFA models trained partly on NC data or on GlobalPhone ([0025](0025-alignment-labelling.md)); whether that output may be published is a legal-office question below.

## Consequences

- [0004](0004-project-scope.md) points here for which data may be trained on.
- Licence facts per source are recorded in [`data/README.md`](../../../data/README.md) and the manifests; [0018](0018-datasets.md) does not sort sources by licence.
- One run set for RQ1.
- A source's licence cannot keep it out of training; only decision 5 and the composition of [0018](0018-datasets.md) can.
- LibriVAD's validation split exists only after `just fetch librivad-val` has generated it from `dev-clean` into its own raw directory, so the unmodified train and test build stays as it is.
- Decision 6 blocks training on TU Dresden Capella and the company cluster until the owner decides otherwise.

## Open questions

- Whether trained weights count as adapted material under CC BY-NC-SA is legally unsettled. Ask the university legal office before release.
- Whether anything built from LibriVAD (generated audio, labels, checkpoints) must be marked NC in the repo docs and the manifests.
- Whether the output of MFA models trained partly on NC data or on GlobalPhone (European Language Resources Association) may be published, as the alignment timings of decision 7 are. Ask the university legal office before release.
- Whether Fearless Steps registration and the TalkBank login meet decision 2 (neither payment nor individual approval). Their access terms have not been checked.
