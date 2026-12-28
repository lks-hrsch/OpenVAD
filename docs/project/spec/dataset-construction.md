# Dataset construction spec

Status: draft for owner review, 2026-11-06.

This spec says how `openvad_train` turns `$OPENVAD_DATA_DIR/datasets/raw` into the OpenVAD dataset: forced-alignment labels, constructed audio samples, and a Parquet index mapping each sample to its split and tier.

Items marked (owner, 2026-11-06) were decided in the design questionnaire.
Unmarked values are proposals the owner may correct; the ones that matter most are listed under [Proposals to check](#proposals-to-check).
Where this spec differs from an ADR, the ADR is rewritten in the same branch.

## Why

OpenVAD's claim is reproducibility on public data (ADR 0004), and RQ1 needs one training set built by open code.
Most speech has transcripts without timings, so forced alignment is part of this work.

## Goals

- Plan every clip of the pool once (owner, 2026-11-06): 16,741.8 kept hours and 31,189.0 sample hours in 52 languages ([ADR 0018](../adr/0018-datasets.md#speech-sources)).
- Produce one Parquet row per sample with a pointer to its 16 kHz audio, labels on the 10 ms grid and metadata (owner, 2026-11-06).
- Point unmodified sources at their files in `datasets/raw`, and store only constructed audio in `data/` (owner, 2026-11-06).
- Provide one Parquet index mapping sample to train, validation or test, and to its tiers (owner, 2026-11-06).
  The tiers are nested (owner, 2026-11-27, [ADR 0018](../adr/0018-datasets.md)).
- Read and write all Parquet asynchronously with Polars (owner, 2026-11-06), except the hashed read of a plan file (see [Layout](#layout)).
- Load metadata and pointers locally with Hugging Face `datasets`, with `load_audio(row)` reading the audio, as in Granary-v2's manifests-only design.
- Rebuild any sample from its row and the raw data.
- Stop cleanly when the share is full and resume once the owner adds storage (owner, 2026-11-06).
- A build stopped early is an interim set: it may be used for training and screening, but headline results wait for the final frozen set (owner, 2026-11-06).
- New storage extends the same mount; all shard paths are relative to the dataset root (owner, 2026-11-06).

## Non-goals

- Uploading anything but the alignment timings. "Hugging Face compliant" is a local format; ADR 0024 forbids redistribution. The timings go to a public Hugging Face dataset repository (ADR 0024 decision 7, owner, 2026-11-25); that upload is not built yet.
- Test-grid and Test-unseen-noise (later configurations). Benchmark preparation and scoring live in `benchmarking/bench` ([benchmark harness spec](benchmark-harness.md)).
- The full 500-clip Praat check of ADR 0025. Only its smaller hand check is in scope, see [Quality bar](#quality-bar). The word tables keep what the later check's sampling needs.
- The training loop, model and DataLoader. Only the narrowband transform they call is in scope.
- Packet loss, PLC, DTX and CNG in the stored audio (owner, 2026-11-06, for packet loss). Packet loss is a train-time step ([ADR 0021](../adr/0021-telephone-channel-simulation.md)). See [Deferred](#deferred).
- Several mixtures per clip: at 2 mixtures the augmented train audio alone needs about 2.94 TB, twice the 1.47 TB in [Constraints](#constraints).

## Anti-goals

- A sample whose labels disagree with its audio timing.
- A second resampler for 8 and 16 kHz conversion (ADR 0009).
- Any step that changes a sample's content because of which sources a run plans or because a budget changed. Adding a source to the configuration is not covered: the re-split and the tier selection read every source of it, so they can move other sources' units and flags, and the plan, re-split and tier digests (`plan_sha256`, `resplit_sha256` and `tiers_sha256`, see [3](#3-plan-every-draw-no-audio), [4](#4-construct-a-pure-function-of-the-plan) and [5](#5-publish-verify-and-report)) are the guard: `construct` and `publish` refuse a plan that is not the one recorded, `publish` refuses a plan made under another re-split or tier selection, and `verify` reports sources planned under different ones.
- Rendered data or training data leaving the share and the workstation's temporary copies (ADR 0024).

## Constraints

- Python 3.12 in the uv workspace, no build logic only in the flake; `tools/` builds use standalone tooling.
- The share has 2.97 TB free (`df` on the share, 2026-11-13).
- The estimated full train set is about 1.47 TB of constructed audio: only the augmented sources are constructed, and their train hours in the re-plan of 2026-12-02 (`just dataset plan --config full`) are Common Voice 20,182.5 h, MLS 1,556.4 h, SWC 685.5 h and FLEURS 275.5 h, 22,699.8 h in all, at 64.8 MB per hour of FLAC (measured on a 2.09 h German SWC slice, [constructed audio](../notes/datasets.md#constructed-audio-size-and-speed)); 22,699.8 h times 64.8 MB per hour is about 1,471 GB (1.47 TB). All splits are 28,336.1 h, 1,836.18 GB. The rate comes from one source. The published Medium audio (`openvad-v1/data`) is 26,666 MiB (27.96 GB) for 510.9 augmented sample hours, 54.7 MB per hour, under the 64.8 MB per hour this estimate uses.
- Millions of small files on SMB take days (`data/README.md`), so loose files per sample are not an option.
- Common Voice is fetched in full (all 53 locales extracted, manifest of 2026-11-13), so plans can be frozen over all of it.
- A plain ffmpeg lacks `libopencore_amrnb` and `libvo_amrwbenc`; the builder needs a build with them (the Nix shells' custom ffmpeg 8.1.3 has both, [data/README.md](../../../data/README.md#ffmpeg-for-dataset-construction)), and construction fails early without it.

## Approaches

The decisive choice was storage, with three alternatives.

- Parquet with embedded audio: the native Hugging Face form, but unmodified sources would be copied, and every split file carries all its audio.
- Loose FLAC files like LibriVAD: easiest to browse, and Hugging Face `Audio` decodes them, but about 15 M files on SMB.
- **Split Parquet files with pointers (owner, 2026-11-06):** constructed audio in tar shards under `data/`, unmodified audio left in raw. Thousands of files, about 145.6 GB saved (the unmodified sources are 2,247.5 h of train audio in the re-plan of 2026-12-02 (`just dataset plan --config full`), at 64.8 MB per hour of FLAC: VoxPopuli 711.2 h, AMI 185.2 h, CallHome 70.1 h, Speech Commands 18.1 h, VOiCES 68.6 h and LibriVAD 1,194.3 h), and the same manifests-only idea as Granary-v2. Hugging Face returns pointers rather than decoded audio.

For the channel chain:

- Everything precomputed: G.711 and the 16 to 8 kHz step are frozen per sample.
- Whole chain at train time: more variety, but ffmpeg gives about 90 to 190x real time per core against roughly 460x needed.
- **Stored codecs with narrowband at train time (owner, 2026-11-06):** cheap random narrowband in training, and a filter change does not force a rebuild of wideband samples.

For alignment with LibriVAD, the owner chose its fixed SNR grid and noise categories, with the padding, the clean and competing talker conditions of the [acoustic mix](#acoustic-mix-augmented-sources) and one mixture per clip because of disk size.

## Output

### Layout

```text
$OPENVAD_DATA_DIR/datasets/processed/openvad-v1/
  README.md                       Hugging Face YAML: one config per published source and an `all` config
  manifest.json                   build level: versions per source, merged licence table (noise set `noise/<set>`, RIR set `rirs/<set>`, talker source `talkers/<source>`), `incomplete_sources`
  manifests/<source>.json         per source: its versions, seeds, licences, raw-source hashes and sample counts
  <source>-index.parquet          one row per sample: split and tiers (`in_small`, `in_medium`)
  <source>-train.parquet          pointers, labels and metadata
  <source>-validation.parquet
  <source>-test.parquet
  data/<source>/<split>/<tier>/00000.tar constructed audio only, about 1 GB of uncompressed FLAC members, in rank order
```

Every dataset is a unit of work and of output (owner, 2026-11-10): it can be planned, constructed, published and verified on its own, while others are still building, and adding one touches no file of another. `publish` needs the raw manifests of every noise pool of the configuration, even for an as-is source, which reads none (see `raw_sources` below).
A source with no rows in a split (LibriVAD val is validation only, and `max_samples` can empty a split) gets no file for it, and its config lists only the splits it has.
As-is sources have no `data/<source>/`.

Working state sits next to it, under `datasets/processed/work/<name>/` with the build configuration's name, so a slice run never overwrites the full build's state, and moves the same way: `index/<source>.parquet` and `index/<source>.manifest.json` (every stage writes its manifest next to its output), `words/<source>/manifest.json`, `words/<source>/dropped.parquet`, `words/<source>/align-timing.json`, `words/release.json` (the release hash and the SHA-256 of every released file, written by `align-release`) and `words/<source>/<language>/<batch>.parquet`, `plan/<source>.parquet` and `plan/<source>.manifest.json`, `fragments/<source>/manifest.json`, `fragments/<source>/construct-timing.json`, and one `fragments/<source>/<split>/<tier>/<n>.parquet` and `.failures.jsonl` per finished shard.

- `publish` merges the fragments and as-is rows of one source into its split files, then regenerates the shared `README.md` and `manifest.json` from all `manifests/<source>.json`.
- Polars reads with `scan_parquet(...).collect_async()` and writes with `sink_parquet(..., lazy=True)` under `collect_all_async`, inside `asyncio`, through one small module. Polars marks `collect_async` unstable, so the version is pinned in `uv.lock`. The exception is `collect_parquet_hashed` (`parquet_io.py`), which `construct` and `publish` use for the plan file: it reads the file's bytes synchronously, because the hash must be of the bytes the rows come from, and collects its queries in blocking mode.
- CPU work stays in worker processes; async covers Parquet I/O.

### Pointers

- `audio_filepath` is relative to `$OPENVAD_DATA_DIR`, so a mount change needs no rewrite, and new storage extends the same mount.
- Unmodified sources (`treatment = as_is`) point into `datasets/raw/...`, and their raw files are never copied or changed (owner, 2026-11-06). That covers VoxPopuli, AMI, CallHome, Speech Commands, VOiCES and LibriVAD. CallHome leaves out 16 Spanish calls that hold no speech, by a deny-list in its adapter applied after the splits are made (owner, 2026-11-14; [notes](../notes/datasets.md#callhome)).
- Constructed samples (`treatment = augmented`) point at a tar in `data/` with `byte_offset` and `byte_length`.
- `load_audio(row) -> np.ndarray` in `dataset/audio.py` is the one reader. `audio_format` selects `flac_tar`, `file` (with `offset` and `duration`, for WAV and Ogg) or `callhome_parquet` (with `row_in_file`, because the mirror embeds audio in Parquet). A `file` or `callhome_parquet` read raises a `ValueError` when it returns 16 samples (1 ms) or more fewer than the row's `duration` asks for, and a `flac_tar` read when it returns fewer bytes than `byte_length`, so a pointer past the end of the audio is an error and never a short or empty array. A shortfall under 1 ms is allowed, because `plan` rounds a clip to whole milliseconds and the last row of a long clip can ask for up to 8 samples past the end of its file.
- `verify` checks that every pointer resolves, and each `manifests/<source>.json` records the tree digest of each raw source in its `raw_sources` (`tree_sha256`, see `data/README.md` and the manifest below), and `verify` reports a raw manifest that now holds another digest. The digest is over paths and sizes, compared as recorded: a re-fetch that changes a path or a size invalidates the set, one with the same paths and sizes does not, and a same-size change in place is caught by nothing.
- Seeking inside long VoxPopuli session files is measured in the [datasets note](../notes/datasets.md#reading-as-is-audio-over-the-share), which has the seek cost and the cost of the whole-file integrity decode on a first read, with the machine and conditions of the measurement.

### Tiers and Hugging Face

- The tiers are nested: Small, Medium, Large and Big, each a superset of the one below, and Big is the whole pool (owner, 2026-11-27, [ADR 0018](../adr/0018-datasets.md)).
  Large is not defined yet.
- Every row of every split carries two flags, `in_small` and `in_medium`.
  Every row is in Big, which has no flag, and Large gets a flag when it is defined.
- A tier is chosen at `plan`, not at `publish` (owner, 2026-11-24).
  The selection needs the `source_n` and `clip_id` of every row of the build, which a published row has dropped, and doing it at `publish` would rewrite every source's files under the build lock.
  It is a pure function of the per-sample sizes of `plan` ([3](#3-plan-every-draw-no-audio)), `select_tiers` in `dataset/tiers.py`, which a replay of the build outside the plan can call too.
  `plan` sets both flags on every row, and `publish` only carries them into the split files and the index.
- The rules are those of [ADR 0028](../adr/0028-small-tier.md) (Small) and [ADR 0029](../adr/0029-medium-tier.md) (Medium) (owner, 2026-11-27):
  - The tiers hold the languages with more than 10 kept hours (`TIER_MIN_KEPT_HOURS`), counted over every row of the build, so a language at exactly 10.0 h is in neither.
  - Per language, the train target is 2 sample hours in Small and 10 in Medium (`TIER_TRAIN_SAMPLE_HOURS`), and validation and test each target an eighth of it (`TIER_EVAL_DIVISOR`).
  - Per language and split, the sources with rows there share the target evenly, and a source with less than its share goes in whole while the rest is shared again.
    As-is sources share like the others.
  - English takes LibriVAD `medium` only (`TIER_SOURCES`).
  - A tier is as speaker-diverse as its hours allow.
  - Small is a subset of Medium in every split, row for row, and `select_tiers` asserts it.
- `select_tiers` applies them as follows:
  - The unit is a row (a sample), not a clip, because a long clip cut into several rows (a CallHome call, an SWC article) cannot meet an evaluation target whole.
  - A row's kept hours are its `source_n` at 16 kHz and its sample hours its `duration`.
    Both are rounded to whole microseconds per row and summed as integers, so no total depends on the order of the rows.
  - The quotas are a water-filling of the target over the sources (`water_fill`).
  - Rows are ordered per language, source and split.
    Within a speaker they rotate over its units, so no unit repeats while the speaker has an unused one.
    A unit is the LibriSpeech utterance (the last `/` segment of the clip id) for LibriVAD and the clip otherwise, and a speaker's rows go by (turn within unit, first rank of unit, rank).
    The speakers then take turns, by (turn within speaker, first rank of speaker, rank).
  - A row without a speaker (a FLEURS clip, a CallHome call) counts its clip as the speaker.
  - A source takes the longest prefix of its order whose sample hours do not pass its quota, and what it leaves of the quota is not passed on.
- `plan/tiers.json` holds the report of the selection (written by every run, the same whichever sources it plans):
  - `tiers_sha256`, the SHA-256 of the sample id and flags of every row of the build in `sample_id` order, which each plan manifest records too.
    It covers the whole build by design, so a change of the rows or flags of any source makes `publish` refuse every other source until all are planned again (owner, 2026-11-24).
  - The constants (`tiers`, `train_sample_hours`, `eval_divisor`, `min_kept_hours`, `sources`), `languages` and `excluded_languages`.
  - `rows`: per tier, language, split and candidate source, the rows taken, their kept hours, sample hours and speakers, and the quota and target, with hours rounded to 0.001 h.
- Each plan manifest counts under `tiers` the rows of that source with each flag.
  `max_samples` cuts rows after the selection and leaves every flag at its value in the whole build.
  `tiers.json` counts the rows before they cut.
- `verify` checks what published rows can show (see [5](#5-publish-verify-and-report)).
  Which rows a tier takes rests on what no published row carries, so the tests of `select_tiers` cover it.
- A tier takes each split from that split of the plan, so its validation and test are subsets of the pool's ([ADR 0028](../adr/0028-small-tier.md)).
- The README defines one config per published source, with `data_files` per split naming that source's Parquet files, and an `all` config (the default) whose `data_files` list, by name and per split, the files of every source that has a `manifests/<source>.json`, with no globs.
  A split file without a source manifest (a failed republish) is never loaded: it is recorded as `incomplete_sources` in `manifest.json`, and `verify` reports it.
  Training loads one dataset, any mix (`load_dataset("parquet", data_files=...)` or `concatenate_datasets`), or `all`.
  Small is `ds.filter(lambda r: r["in_small"])` and Medium is `ds.filter(lambda r: r["in_medium"])`, in every split.
  Big is every row of a build in which every source with planned rows has a manifest whose `complete_tiers` holds `big`.
- Samples carry a stable random order, `rank = blake2(sample_id)`, which orders the shards and the `max_samples` cut and fixes the order in which a tier takes rows.
- `load_dataset` returns pointers, labels and metadata. It never decodes audio; that follows Granary-v2's manifests-only design.

### LibriVAD splits

- Train: `medium` train, as generated, NonConcat and Concat.
  The tiers take English from LibriVAD `medium` only, each split of a tier from the same split of `medium` ([ADR 0028](../adr/0028-small-tier.md), owner, 2026-11-27).
  The full build does not plan LibriVAD `small`, which re-mixes the same utterances (owner, 2026-11-27, [ADR 0018](../adr/0018-datasets.md)).
  Only its test split is used, as an independent benchmark row, and nothing trains on its train split (owner, 2026-12-01); its adapter and fetcher stay for that test split, which ADR 0020 and ADR 0024 name.
- Validation: `medium` val from LibriSpeech `dev-clean`, about 27.4 h NonConcat and 35.2 h Concat (owner, 2026-11-06).
- Test: `medium` test from `test-clean`, as generated (owner, 2026-11-06). It stays ADR 0020's benchmark, reported per dataset, and is never trained on.
- `dev-clean` and `test-clean` reach validation and test through LibriVAD only, and never reach train.
- Upstream `create_LibriSpeech_wav.py` converts only two splits at the pinned revision, while `create_LibriVAD.py` and `create_LibriSpeechConcat.py` already handle `val`, and `Files/Noises/*_val.wav` and the `dev-clean` alignments exist.
- `just fetch librivad-val` generates it into `datasets/raw/librivad-val/`, with its own manifest, so the unmodified train and test build stays as it is (14,634 NonConcat and 7,344 Concat clips).

### Columns of the split Parquet files

| Column | Type | Meaning |
| --- | --- | --- |
| `sample_id` | string | stable, `<source>/<clip or chunk id>` |
| `audio_filepath` | string | relative to `$OPENVAD_DATA_DIR` |
| `audio_format` | string | `flac_tar`, `file` or `callhome_parquet` |
| `byte_offset`, `byte_length` | int64, nullable | constructed samples, position inside the tar |
| `offset`, `duration` | float64 | seconds; `offset` is 0.0 for constructed samples |
| `row_in_file` | int64, nullable | CallHome only |
| `labels` | list of uint8 | one per 10 ms frame: 0 non-speech, 1 speech, 2 masked |
| `band` | string | `wide`, `narrow_leg` or `narrow_native`, see [train time](#train-time-narrowband) |
| `in_small` | boolean | in Small, every split; set by `plan`, never null in a published file |
| `in_medium` | boolean | in Medium, every split, and true on every row of Small; set by `plan`, never null in a published file |

Metadata columns follow: `rank`, `source`, `language`, `speaker` (nullable), `licence`, `treatment` (`augmented`, `as_is`), `speech_ratio`, `condition`, `noise_source_ids`, `noise_offsets`, `snr_db` (nullable), `tir_db` (nullable), `baseline_snr_db` (nullable), `room`, `rir_id` (nullable), `handset`, `agc`, `clip_drive_db`, `suppression`, `codec`, `bitrate`, `codec_delay_ms`, `transients`, `gap_ms`, `dither_dbfs`, `segments`, `talker_spares`, `talker_used`, `aligner` (nullable), `seed`.

There is no loss pattern column: the stored audio has no packet loss, which is a train-time step ([ADR 0021](../adr/0021-telephone-channel-simulation.md)).

`noise_source_ids` holds paths relative to `$OPENVAD_DATA_DIR`, with `noise_offsets` the sample each is read from. A WHAM! file carries its channel as `#0` or `#1`. For babble the six paths are the talkers' files and for SSN the one the filter is fitted to. A competing talker has no noise file: `segments` holds `clip_id`, `start_n` and `end_n` (samples of the constructed sample), `rir_id`, `lowpass_hz`, and the talker's `source_path` and `source_offset_n`.

`talker_spares` and `talker_used` record the spare talker reads (owner, 2026-12-01; the rule is under [Acoustic mix](#acoustic-mix-augmented-sources)).
A talker read is one competing segment, one babble talker or the SSN talker, in the order of `segments` or of `noise_source_ids`.
`talker_spares` holds one list per talker read, of its spare reads as `source_path` and `source_offset_n` in the order `construct` tries them.
`talker_used` holds one integer per talker read: 0 for the primary read, which `segments` or `noise_source_ids` and `noise_offsets` name, and k for the k-th spare.
So read i took `talker_spares[i][talker_used[i] - 1]` if `talker_used[i]` is above 0, and else the primary, with the length of the primary.
`segments` and `noise_source_ids` always name the primaries, and the `clip_id` of a segment names the primary's clip even when a spare was read.
Both columns are empty lists on a row without a talker, and `talker_used` is empty in the plan, where `construct` has not read anything yet.

`plan/<source>.parquet` holds these columns, with null pointers on constructed rows until `construct`, plus `split`.
It also holds `clip_id`, `shard`, `source_path`, `source_offset_n`, `source_n`, `speech_offset_n`, `total_n`, `speech_ms` and `mask_ms`.
These are plan-only and dropped at publish, except what pointers need.

`<source>-index.parquet` holds `sample_id`, `split`, `in_small`, `in_medium`, `source`, `treatment` and `audio_filepath`: the quick map of the whole set, without labels.

Each `manifests/<source>.json` records that source's `plan_version`, global seed, commit, `commit_dirty` and `commit_changes` (copied from the fragments manifest, or from the plan manifest for a source with no shard; `publish` never reads them from git), `plan_commit` and `plan_commit_dirty` (from the plan manifest), `publish_commit` and `publish_commit_dirty` (of the code that publishes, which computes the as-is labels; the full build refuses a dirty tree here too), ffmpeg version and build flags, plan SHA-256, `resplit_sha256` and `tiers_sha256` (the re-split and the tier selection the plan was made under, copied from the plan manifest and never null, because `publish` refuses a plan whose manifest has none), `config_sha256` (a hash of the draw-relevant `BuildConfig` fields), the MFA version and per-language models (null for sources without MFA), its licences, the tree digest (`tree_sha256`, over the sorted paths and sizes of the fetched files, see `data/README.md`) of each raw source in `raw_sources`, which is the source itself, every noise pool of the configuration (`cfg.noise`, as-is sources included, so an as-is source needs those raw manifests to publish), `librivad-val` when its rows read it, `rirs` when a row has a RIR, and the source of every talker file a row read, and which for the source itself must equal the digest its index recorded (a comparison of recorded digests, which catches a re-fetch; the tree is not walked), the delay table, the resampler coefficients' hash, its sample counts per split, its `state` and its `complete_tiers` ([5](#5-publish-verify-and-report)).
The build-level `manifest.json` lists the version fields per source instead of one build-wide value, and holds the merged licence table, the delay table, the resampler coefficients' hash and `incomplete_sources`.
Datasets of one build may be built at different times, with different commits, ffmpeg versions or configuration values (owner, 2026-11-10): reproducibility is per dataset, and the README says so.
`plan` writes `commit` and `commit_dirty` into each plan manifest, and `construct` into `fragments/<source>/manifest.json` when a source starts; a later run of that source at another commit or tree state appends `{commit, commit_dirty, override}` to its `commit_changes`. The full build is the exception (owner, Q12, 2026-11-20): its final plan, construct and publish run from one signed tag, so `plan`, `construct` and `publish` of the `full` configuration refuse a tree that is not a clean git checkout (the refusal lists the first lines of `git status --porcelain`), and `construct` refuses to resume a source whose last recorded commit is another one unless `--allow-commit-change` is given, which is recorded as `override: true`. The `slice` configuration records and goes on.

### File rate

- Everything stored is 16 kHz (owner, 2026-11-06). Sources above 16 kHz are converted with ffmpeg (one German Common Voice MP3 measured 44.1 kHz), with the version recorded (ADR 0009).
- Nothing is stored at 8 kHz ([ADR 0021](../adr/0021-telephone-channel-simulation.md)).
- CallHome's mirror holds 8 kHz telephone audio in 16 kHz files. It is stored unchanged, with `band = narrow_native`.
- Every pointed-at raw file is 16 kHz already (`data/README.md`, datasets note); `verify` checks this on a sample.

## Pipeline

Stages run in order, each writing its output and a manifest.
`just dataset <stage>` calls `python -m openvad_train.dataset <stage>`.

`index`, `align`, `plan`, `construct`, `publish`, `verify` and `report` take `--source <name>`, repeatable (owner, 2026-11-10): with none a stage runs every source of the build configuration, one after another, and it refuses a source that is not in the configuration. The other stages (`align-release`, `train-g2p`, `train-model`, `train-model-check`, `handcheck-*` and `ready-compare`) take no `--source`.
`index`, `align`, `plan` and `construct` take a lock `<stage>-<build>-<source>`, so one dataset cannot run a stage twice and two datasets can run at once in two shells. `publish` takes the source's `construct-<build>-<source>` lock, so a source cannot publish while it builds, and the build lock `publish-<build>` (see [5](#5-publish-verify-and-report)). `plan` also takes `construct-<build>-<source>` for each source it plans, so a re-plan never runs under a `construct` or `publish` that is reading the plan, and both of those hash the plan bytes they parsed, not the file in a second read, so the `plan_sha256` they compare and record is always that of the rows they used. Apart from that the locks of one source do not exclude each other across stages (an `index` beside a `plan`, say); a `construct` or `publish` that finds a plan other than the one its shards were built from refuses it (`PlanMismatch`).
When the share fills, each dataset keeps whatever it has built, so the interim mix depends on which runs went first; the report and the build manifest state the built hours and bytes per dataset and split.
A source's plan is the global plan filtered to that source, row for row except the `shard` column, as long as no `max_samples` cuts it, because the seed formula and the source-independence rule already guarantee it, and because the re-split of `plan` is the same whichever sources a run plans (it reads the index of every source of the build, see [3](#3-plan-every-draw-no-audio)).

### 1. `index`: what clips exist

One adapter per source in `sources/<source>/adapter.py`, next to its fetcher, returns clip rows: clip ID, audio path, offset and duration, language, speaker, split, licence, transcript or label source.

- Splits follow [ADR 0018](../adr/0018-datasets.md#splits): a source's official split where it has one, else its own. `plan` then re-splits each language (see [3](#3-plan-every-draw-no-audio)), so a clip's split in the plan can differ from its split in the index, which `plan` leaves as it is.
- Common Voice's official dev and test are per locale, so a Cantonese speaker can be in both validation and test of the one language `yue` (its locales `zh-HK` and `yue`). Each such speaker moves whole into the split where it has more clips of the two, ties to test (owner, 2026-11-20; `RESPLIT` and `_resplit` in `sources/commonvoice/adapter.py`), and the index manifest counts them under `adapter` as `yue_resplit_speakers`. `index` changes no other language's split; the other overlaps stay as published (see the [datasets note](../notes/datasets.md#common-voice)).
- AVA-Speech, Fearless Steps, Picovoice and Simsamu are never read. LibriSpeech `dev-clean` and `test-clean` are never read directly. LibriVAD val may enter validation only, and LibriVAD test may enter test only (ADR 0024).
- Reserved speakers: 5% per language, at least one, in groups with two or more speakers, on train and on dev and test separately, feed babble and competing talkers only and are never foreground (ADR 0022, ADR 0018). As-is sources reserve none, because they produce no augmented row and the talker pool takes augmented sources only.
- FLEURS has no speaker IDs, so it reserves nothing. Languages with under 50 speakers draw babble from any language; Japanese and Mandarin do so half the time (owner, 2026-11-03).
- SWC audio parts at exactly 8 kHz (6 of 5,521 articles) are left out and listed in the manifest's `adapter.eight_khz`, so `plan` and `construct` never see them: ADR 0009 sends 8 kHz audio through the OpenVAD resampler. The resampler exists (`openvad-core`, exposed by `openvad-rs`) and `narrowband.py` and the AMR-NB leg of `codecs.py` use it for the 16 to 8 to 16 kHz round trip, but `decode_16k` does not call it and still refuses an 8 kHz file (owner, 2026-11-13). Only the clips change: reader splits still come from every article's hours, and the other parts of a multi-part article stay. Other rates (8.8 and 11.025 kHz) go through ffmpeg.
- SWC articles without a reader name (151 of 5,396 aligned articles, 23.2 h) are left out whole and counted in the manifest's `adapter.readerless` as `articles` and aligned speech `hours`, for the languages indexed (owner, 2026-11-18). They would bypass the speaker cap, which exempts clips without a speaker, and no validation or test check can reach them. Reader splits do not move, since these articles carried no reader hours, and an article that is both reader-less and 8 kHz is counted only as reader-less. No SWC clip has `speaker = None`.
- An SWC clip's `duration_s` is the part's audio, not its file: when the last 5 s of a part are digital silence (exact zeros, which `read_span` refuses like any span under −70 dBFS), the index sets it to the end of the last non-zero sample, found with soundfile reads of the tail only. The reserved talkers of one reader are padded this way (21 files, one of them 1,801 s long with audio to 374 s), and `talker_offset` draws over `duration_s`, so with the header's length most babble reads fell into zeros and failed (owner, 2026-11-14). A part without such a tail, a part that is silent throughout and a part libsndfile cannot read keep the header's length. `timings` still runs over the header lengths, so word times and the offsets of later parts do not change; `plan` cuts a foreground clip's masks to `duration_s`. No schema or `BuildConfig` field is involved.
- These adapters also drop rows the source lists, each counted in the index manifest's `adapter`: VoxPopuli keeps one row per `id_`, the one with the smallest start offset (`duplicate_ids_removed`); VOiCES drops a recording that the devkit delay table does not list or whose measured lag differs from it by more than 16 samples, 1 ms (`no_devkit_delay`, `delay_disagrees_with_devkit`); LibriVAD keeps a wav only if its label file is as long as it or one sample shorter (`label_one_sample_short` counts the second case) and drops every other (`label_length_mismatch`, per split), the label that is longer than the wav included.

### 2. `align`: labels as intervals

The canonical artefact is a table per batch: clip ID, word or turn intervals in ms, mask intervals, `kind` (`word`, `turn`, `frame`), MFA metrics and provenance.
TextGrids stay on local temporary disk and are converted, then deleted.

Non-MFA sources:

| Source | Input | Notes |
| --- | --- | --- |
| SWC | word timings | an unaligned token inside a gap, or a gap of 2 s or more, makes that gap masked; a word over 5 s is masked (proposal 13) |
| AMI | manual word XML | vocal sounds excluded; crosstalk is non-speech |
| CallHome | turns | union of both sides is speech; ±0.25 s masked around every turn boundary of either side (ADR 0022) |
| VOiCES | Zenodo alignments | shifted by the delay measured by cross-correlation |
| LibriVAD | frame labels | used as they are: per-sample `int16` to 10 ms by majority |
| Speech Commands, background noise | none | non-speech |

MFA sources are Common Voice, MLS, FLEURS, VoxPopuli (`invalid` rows dropped) and Speech Commands.

- **Batches:** clips are taken in rank order per speaker, one MFA run per batch, keeping each speaker's clips together for fMLLR.
- **Thresholds:** per language and source, the drop thresholds that depend on data are fitted once on a calibration batch and then frozen, so later batches cannot change earlier decisions. The first batch is not used, because rank order puts the most prolific speaker first and one voice would set the thresholds. The calibration batch takes clips in rank order, at most 10 per speaker, up to 1000 clips (a clip without a speaker counts as a speaker); its alignments are discarded and its clips go through the normal batches. Only calibration clips that pass the fixed rules (wider beam, word and phone length, coverage, first 20 ms) are fitted on and counted, because the thresholds should describe acceptable alignments. With fewer than 50 of them the language is not aligned and the manifest records `too_few_to_calibrate`. Its composition, rank cut and the counts before and after the fixed rules are in the manifest and in `rules.json`, or in `calibration.json` for a language that did not calibrate; the fitted rules are in `rules.json` and the manifest.
- **Cap (owner, 2026-11-03 and 2026-11-24):** at most 8 h per speaker and source, counted over the clips that survive. `plan` walks the clips of each speaker that kept a timing in rank order and stops before the first that would pass 8 h, so a speaker whose clips fail alignment is filled up to 8 h from later clips in rank order. `align` sends MFA more than that: it walks rank order per source, language and speaker with its own bound of 30 h (`ALIGN_SPEAKER_CAP_HOURS`) and refills the room that dropped clips leave, so every speaker keeps at least the 8 h of survivors that `plan` takes. `align` walks per source, language and speaker, which is an upper bound; the cap that counts is `apply_cap_rank` keyed (source, speaker) over the surviving MFA timings in rank order, applied in `plan`. Both stages count audio seconds (`duration_s`) for MFA sources, because `align` must decide before any alignment exists. A source that is not MFA-aligned (SWC, AMI, CallHome, VOiCES and LibriVAD) has its timings when `index` runs, so `index` drops a clip with no speech as `no_aligned_word` and applies `apply_cap_rank` itself over speech seconds (the word union at G = 0); a clip without a speaker, such as every CallHome call, is not capped. `index` records the cap it applied in the source's manifest as `speaker_cap_hours` (null for an MFA source), and `plan` refuses a non-MFA source whose index has another value or none, rather than plan two caps as one: run `index` for it again. A source with no speaker at all (`speakers: 0` in the manifest, as every CallHome call) is never capped and keeps its old index. The cap is part of `config_hash`, so a plan or a constructed shard made at another cap is refused by `construct` and `publish`. SWC's reader splits count each reader's hours up to the cap, so the cap moves them too.
- **Drop rules:** ADR 0025 as written (owner, 2026-11-06), with Speech Commands exempt from the speaking-rate and first-20-ms rules and VoxPopuli exempt from the first-20-ms rule only (owner, 2026-11-13: VoxPopuli clips start at the upstream VAD onset, so MFA puts the first word at 0 ms; its speaking rate is still judged). `state.json` does not hash the drop rules, so a change of a rule does not undo drops on resume: the work directories it touches are removed by hand. The speaking-rate rule scales the median absolute deviation by 1.4826 (the usual estimate of sigma; unscaled, three deviations are 2.02 sigma and drop 4.3% of a clean population), stored in `rules.json`; the owner is to confirm this reading.
- **Out-of-vocabulary words:** a G2P model where one exists, passed to `mfa align` as `--g2p_model_path` (`--use_g2p` exists only on `align_hf`, `align_one` and `adapt` in MFA 3.4.3 and 3.4.4). Dutch has the VoxCommunis lexicon `nl_epi_lexicon17` and a rule-based Epitran `nld-Latn` pronunciation for the words it lacks, appended to the lexicon by `align` (owner, 2026-11-13); the words that stay without one become `spn`. A word not in the shipped lexicon goes to one fallback per language (owner, 2026-11-20): Epitran for the languages in `lexicon.EPITRAN_CODES` (the six the owner put on that route, with the research's out-of-vocabulary fit bn 94.7%, ky 98.1%, uz 97.1%, mn 99.1%, ta 95.3%, it 86.5%, besides Catalan, Dutch and Kinyarwanda), otherwise the row's G2P model: an official row's own, or, for a word-level lexicon, `<language>_openvad` (except Belarusian, Kabyle and Kazakh, below), trained once with `mfa train_g2p` on the shipped lexicon alone by the stage `just dataset train-g2p --config <build> --language <language>` and placed under `models/mfa/g2p/<language>_openvad/<version>/`. `align` refuses a language whose G2P model is missing and names that command. XPF is not used. Cantonese transcripts get one word per Han character, the unit of its lexicon, and Cantonese has no G2P: a character it lacks becomes `spn`. Belarusian, Kabyle and Kazakh have a word-level lexicon, no Epitran code and no G2P model (their rows of `dataset/mfa_models.tsv` name none), so a word their lexicon lacks becomes `spn` too, as it does for Cantonese.
- **Text:** Japanese and Mandarin use the MFA tokenisers.
- **Numerals (owner, 2026-11-13):** a clip whose transcript has a digit is not sent to MFA and is dropped as `numeral`, the digits-only case included. A digit is any character `str.isdigit` accepts: every Unicode decimal digit (Thai, Arabic-Indic and full-width ones count) and the superscript, subscript and circled digits. Fractions, Roman numeral characters and CJK numeral ideographs do not, because the ideographs are ordinary Mandarin and Japanese words and Latin letters cannot tell a Roman numeral from a word. MFA turns each digit word into `<unk>` and labels it one `spn` phone as long as the whole spoken number, so the fixed 500 ms phone rule dropped 67 to 90% of such clips; in a selection of aligned FLEURS languages, 18 to 30% of the clips have one. Their labels would be guesses. `numeral` happens before MFA like `no_transcript` and `decode_failed`: the quality bar counts neither a failure nor a fixed-rule drop for these clips, and does not count them as sent. The skip is inside each MFA round, so the batches, the calibration selection and `state.json` do not change and a finished run stays valid; a numeral clip leaves room under the cap like any clip that is not aligned, and the calibration run does not align or count it (`sent`, the clips MFA got, and `numeral` beside `clips` in the manifest and in `rules.json`, or in `calibration.json` for a language that did not calibrate and so has no `rules.json`; that language is judged on `sent`).
- **Models:** one committed table, `dataset/mfa_models.tsv`: language, acoustic model, dictionary, G2P, each with the release version to download, a note and a `status` (`downloaded`, `listed` or `external`), following `docs/project/notes/forced-alignment.md`. The provenance of every row records the version read from the downloaded model.
- **No path:** a language with an acoustic model but no lexicon gets a rule-based lexicon (Epitran). If it fails the quality bar, the language follows the failure rule below (owner, 2026-11-06).
- Audio is read from a temporary local copy, per batch, on the workstation (ADR 0024).
- **Unreadable input (owner, 2026-11-18):** a clip that does not decode is dropped as `decode_failed` with the error text in its `metrics` (paths relative to the data root, since the drop tables are published), and the calibration record counts them (`decode_failed`). A source file that is missing or cannot be opened stops the run, and so do more `decode_failed` clips in one MFA round or one batch than max(2 clips, 1%): no table of that batch is written and no `calibration.json` or `rules.json`, so the batch is redone once the input is readable instead of finishing with no rows.
- An `external` row is a model chosen outside mfa-models (VoxCommunis on Hugging Face, HKCantonese on GitHub, or self-trained `<language>_openvad`): no fetcher downloads it, so third-party files are placed by hand under `models/mfa/<kind>/<name>/<release>/` (and self-trained models by `train-model` / `train-g2p`), and `align` checks every external model of the run before it aligns any language and names all that are missing.
- **Catalan (owner, 2026-11-17 and 2026-11-20):** no usable model exists, so OpenVAD trains one, `ca_openvad`, an `external` row whose release `v1` is placed by `just dataset train-model --config full --language ca` (`dataset/train_model.py`) instead of by hand. The training data are the Common Voice clips of the build's index in the `train` split only, so no validation or test speaker is heard; clips whose transcript never reaches MFA (none, a numeral, nothing left after `prepare_transcript`) are left out; each speaker keeps its leading clips in rank order within 10 h, a cap of this corpus alone, apart from the build's speaker cap; of those, the clips of lowest seeded rank (`_blake2_64` of the global seed, `mfa-train` and the clip id) within 100 h are the corpus. The lexicon is Epitran `cat-Latn` over the corpus words, built by the code `align` uses (`align.lexicon_words`, `lexicon.build_lexicon`), so the model's phone inventory is that lexicon's and alignment uses the same pronunciation source. The corpus (16 kHz WAV and `.lab` per clip, one folder per speaker, decoded as `align` decodes) and MFA's files go to a local directory (`--work-dir` or `OPENVAD_STAGE_DIR`), never the data directory; `mfa train --clean -j 12` runs on the CPU (MFA has no GPU path), and the zip is placed at `models/mfa/acoustic/ca_openvad/v1/` with `ca_openvad.zip.provenance.json` beside it (OpenVAD commit and dirty flag, MFA version and commit, command lines, machine, start, end and wall time, seed, index SHA-256, clips and their digest, hours, speakers, lexicon SHA-256, SHA-256 of the placed model) and `ca_openvad.zip.clips.txt` (the sorted clip ids). A placed release is never overwritten; a run that fails keeps its local work files and names them. `ca_openvad` passes the bar on a sample of up to 3,600 clips per source: Common Voice sent 3,600 clips, aligned 3,597, failure rate 0.08%, drop share 1.31%; FLEURS sent 2,914, aligned 2,913, failure rate 0.03%, drop share 2.78%.
- `align --languages` naming a language that is held out, or held (`held_for`, so a source and language pair counts) in every MFA source the run chose, is an error; so is one that a hold keeps out of every chosen source that has it, because nothing would be aligned. A language held for only some sources is aligned in the others, and a name that no chosen index has is left out with a warning, so a runner may pass one list to every source.
- `align --source` names an MFA-aligned source and writes under `words/<source>/`; naming a source that is not MFA-aligned is an error, and with no `--source` such sources are skipped.
- Several hosts may align one build at once. A language is aligned under the share lock `align-<build>-<source>-<language>`; a language another live process holds is skipped with a warning and left to it, so the same command on two hosts takes the languages from a shared queue. A run that left a language to another run exits 3 after all its other work (other languages, the manifest merge) and names those languages at the end; 0 means nothing was left and 1 a failure (owner, 2026-11-20). A shutdown (SIGTERM) or a closed terminal (SIGHUP) stops every `dataset` and `fetch` stage as Ctrl+C does, so its locks are released; after the first of them both are ignored, so a second one (a systemd scope stop sends SIGTERM and then SIGHUP) cannot cut that cleanup short, and a SIGHUP ignored at start (`nohup`) stays ignored. The stop reaches the main thread even when the kernel hands the signal to another thread (a BLAS or thread pool), which would otherwise leave a blocked main thread running with its locks held. What is per source (`dropped.parquet`, `align-timing.json` and `manifest.json`) is written under the lock `align-<build>-<source>`, which a run also takes once before it aligns the source, so that it never aligns beside a run that holds that name. The manifest merges: a run replaces the entries of the languages it aligned and keeps the others, except those of a held-out language, which are dropped, so partial runs add up to one manifest that judges every language `plan` reads. Deleting `words/<source>/manifest.json` resets it: the next runs write entries only for the languages they align.
- **Release (owner, 2026-11-18, ADR 0024 decision 7):** once the full alignment is complete, `just dataset align-release --config full` writes `words/release.json` from the tables and prints the release hash, and changes no table. It lists, per file, the SHA-256 of the word tables, the drop tables, `rules.json` and `state.json` of each language and the align manifest of each MFA source (not `dropped.parquet`, `align-timing.json`, `calibration.json` or `lexicon.dict`), and the release hash is the SHA-256 of that list as `sha256sum` prints it. It refuses while an align lock of the build is held, a language has tables or a state the align manifest does not judge, a language with `rules.json` lacks the words table of a batch of its `state.json`, an index language is neither judged nor held out, a source has no words table, or a held-out language still has tables (delete them or lift the hold). With `alignment_release` set it also refuses tables that do not hash to that release, and leaves `release.json` as it was. `align` refuses a configuration that names `alignment_release`, so frozen tables are never aligned over. The tables then go to a public Hugging Face dataset repository (owner, 2026-11-25), and the full configuration names the hash in `alignment_release`.

#### Quality bar

The quality bar (owner, 2026-11-06) is an automatic bar per language and a hand check.

- **Languages (owner, 2026-11-10):** `BuildConfig.held_out` maps a language code to the reason it waits; `HELD_OUT` in `config.py` holds Abkhaz. Only the codes enter `config_hash`, not the wording of a reason. Every row of `mfa_models.tsv` names a model (owner, 2026-11-20), and [ADR 0025](../adr/0025-alignment-labelling.md#quality-bar-and-hand-check) says which model labels the languages with a substitute or `external` one; each of them is judged by the bar.
- **Holds of the full build (owner, 2026-11-21):** the one list. `BuildConfig.held_out_pairs` maps `<source>/<language>` to the reason, beside `held_out` (a language in every source); `BuildConfig.held_for(source)` joins the two for one source (a language held both ways keeps the reason of `held_out`), and `align` (`aligned_languages`, the manifest write), `plan`, `align-release` and the report's pool read it, never `held_out` alone, wherever the source decides. The pairs enter `config_hash` by code like the languages (reasons never do), and a key that is not `<source>/<language>` is refused.
  The `full` hash is pinned in `training/tests/openvad_train/dataset/config.py` (`GOLDEN_FULL_HASH`).
  A failing pair is excluded unless ready-made TextGrids of proven high quality exist for it (owner exception rule); none qualifies. The holds, each pair's rate measured on a calibration sample:

  | Held | Reason |
  | :-- | :-- |
  | `ab` (every source; the language is in Common Voice only) | owner ruling of 2026-11-21: left out of the dataset, although its failure rate is within the bar |
  | `voxpopuli/it` | failure rate 10.64%, over the 1% bar |
  | `fleurs/bg` | failure rate 5.19% (same) |
  | `fleurs/bn` | failure rate 6.69% (same) |
  | `fleurs/cy` | failure rate 11.97% (same) |
  | `fleurs/hu` | failure rate 17.32% (same) |
  | `fleurs/yue` | failure rate 5.67% (same) |

  Every other pair over the bar has no hold: it is aligned, and `plan` leaves it out ([ADR 0018](../adr/0018-datasets.md#speech-sources)).
  A held pair is not aligned; the held languages' clips stay in the index and still donate talkers.
- **Automatic bar per language:** the alignment failure rate.
  A language fails when more than 1% of the clips sent to MFA fail alignment (owner, 2026-11-27, [ADR 0018](../adr/0018-datasets.md)).
  Every language is judged by this bar (owner, 2026-11-10), and a pair that fails it is left out (owner, 2026-11-21).
  The fixed rules still drop every clip that breaks one, and the reports print the fixed-rule drop share of each source and language as an information figure, which no verdict reads (owner, 2026-11-21).
  The `full` configuration carries the bar as `quality_bar` (`OWNER_BAR`, one threshold, `max_failure_rate`), and it is recorded in the plan manifest and hashed into `config_hash`.
- **Hand check:** the owner labels 200 clips in Praat, 25 per language, sampled across score quantiles and labelled blind to MFA, plus 25 VoxPopuli clips whose first word starts at 0 ms. `handcheck-score --config full` scores them against the MFA output of the `full` build, the align run that Small and Medium use, so the score is the label quality of the tiers (owner, 2026-12-01). A language passes at 90% frame agreement on the 10 ms grid, and one below it goes to the owner. The sample, the pass criterion, the `none` marker and the reported figures are in [ADR 0025](../adr/0025-alignment-labelling.md#quality-bar-and-hand-check).
- **Newly aligned languages (owner, 2026-11-20):** every language first aligned after 2026-11-20, Italian and Catalan among them, gets its own sample of 10 clips, numbered from h0226 and drawn from its aligned clips of the full build once its alignment has finished; `--new-languages` refuses a language that already has a sample for the build; each must reach 90% frame agreement, and one below goes to the owner ([ADR 0025](../adr/0025-alignment-labelling.md#quality-bar-and-hand-check)).
- **Hand-label store (owner, 2026-11-20):** all hand labels are in `$OPENVAD_DATA_DIR/datasets/manual/` (`manual_dir` in `handcheck.py`, the one place the paths come from): `README.md` (how to label: the `speech` tier, the `none` marker, the checks for empty text and tabs), `index.json` (clip name to source, language, `clip_id`, `n_samples` and `sha256`, nothing of MFA, so a labeller can read it), `clips/hNNNN.wav` (every clip once) and one directory per labeller, `<USER>/`, with a hard link of the wav of each clip handed to them and their `hNNNN.TextGrid` beside it. Names are `h0001` to `h9999`, used once across builds. A labeller's code is three capital letters (first letter of the first name, first two of the last name; the owner is LHI), and the scorer refuses any other directory name. The MFA side stays out of the store, in `work/<build>/handcheck/` (`key.json`, found by `clip_id` through the index, and `report.json`).
- **Tooling:** `just dataset handcheck-sample` draws clips into the store (WAVs in `clips/`, the index, the build's `key.json`) and names the range it drew; nothing is handed to a labeller until the owner runs `handcheck-add-user XYZ` (makes the directory, once) and `handcheck-assign XYZ h0226-h0300` (hard-links the wavs in and adds a blank TextGrid for each, never over one that is there). `just dataset handcheck-score --config <build>` scores every clip of the store against the build's words tables and writes `report.json`. The default languages of a draw are English, German, Italian and Catalan less those the configuration holds out (`held_out`, a language in every source; neither configuration holds any of the four). Two more draws add to the store (the names are the first free run from h0201 or h0226 on, no file or label already there is touched, and a clip already in the store is not drawn again): `--voxpopuli-zero-start` draws the 25 VoxPopuli clips whose first word starts at 0 ms (h0201 on), and `--new-languages` draws the sample of each language in `--languages` (required: each a row of the model table, named by the operator once its alignment has finished in every source; h0226 on, 10 clips each), so the operator draws as languages finish. `--exclude-dropped` applies to the plain draw and to `--new-languages`; the VoxPopuli draw leaves the (source, language) pairs the plans drop out by default (`--include-dropped` draws from them too), cuts its strata over the pooled clips that are left, and is drawn once per build (a second run is refused). Every draw and `handcheck-assign` hold the share lock `handcheck-store`, create each wav new, make the wavs in `clips/` read-only (the labellers' links share the inode; where the share refuses the `chmod` this logs one warning per reason and the sha256 is the only guard) and record their sha256 in the index; `handcheck-assign` refuses a wav that no longer has it and says clearly when a hard link is impossible (no copy fallback). `handcheck-score` refuses to run when `index.json` does not exist or the build's `key.json` lists a clip the index lacks, and copies a report it replaces to `report.<date>.json` (the date it was written). It scores each clip against the speech intervals and mask of the words tables as they are now, never those `key.json` kept at the draw (a language aligned again since would otherwise be scored against labels training no longer sees; owner, 2026-11-24): a clip the tables no longer hold is left out (counted in `left_out`), and the report's `drift` has how many of the key's clips were checked and how many differ now (`drifted`) and the names `dropped`, which `handcheck-score` prints. `handcheck-score` pools the frame agreement per language, marks it `pass` at 90% or more and `owner` below, and lists the languages for the owner; a clip whose only interval is `none` scores as labelled silence; each onset or offset without a partner within 50 ms is a miss, printed and counted in the shares within 20 and 50 ms; the VoxPopuli clips are also reported as the group `voxpopuli-0ms`; where several labellers labelled a clip it scores their frame-wise majority (a tie is speech) after the gap rule has been applied to the majority's runs, and the report has each labeller alone and the inter-annotator frame agreement ([ADR 0025](../adr/0025-alignment-labelling.md#quality-bar-and-hand-check)). The dataset report shows this score of the hand-labelled clips against the build's words tables.
- **Ready-made TextGrids (owner, 2026-11-21, Q39):** a ready-made TextGrid replaces our MFA labels only if it is hand labelled or more accurate than our output, and neither set is, so the labels stay ours. `just dataset ready-compare --config <build> [--per-language N] [--languages a,b]` is the comparison for the owner, who decides per language. It is read only: it reads the VoxCommunis zips that `just fetch voxcommunis` keeps (never unpacked), the hand labels in the store and the words tables of the build, and writes `work/<build>/handcheck/ready-report.json` and `ready-report.md` (a different earlier report is kept as `ready-report.<date>.json`) and nothing else. It scores with the metric of ADR 0025 through the functions of `handcheck-score` (gap rule with the build's G, one mask for both sides, 10 ms frames, boundaries within 20 and 50 ms): for the hand-labelled Common Voice clips that an archive covers, the frame agreement of VoxCommunis and of our labels against the hand label and their paired difference with a 95% bootstrap interval over clips, per language and pooled; and for every language with an archive and words tables, the frame agreement and signed median boundary offsets between our labels and VoxCommunis on a seeded sample (500 clips by default, `--per-language 0` for all), with a language flagged below 90% frame agreement or beyond a 30 ms median offset. The FLEURS TextGrids (`mahesh27/fleurs-textgrids`, CTC segmentation, automatic) and the Catalan archive are not part of it. See the [forced-alignment note](../notes/forced-alignment.md#ready-made-textgrids-owner-ruling-2026-11-21).
- **Self-trained model (owner, 2026-11-20):** for a language whose model OpenVAD trained (Catalan), `just dataset train-model-check --config <config> --language <language>` prints the share of the Common Voice clips sent to MFA that `low_loglik` and the fixed rules dropped, for validation and for train, over the finished batches, and names the owner when validation is more than 5 percentage points above train. It refuses a language whose row does not name its self-trained model, and a split with no clip sent. It reports only and changes no table.
- **Failure rule:** a failing language is dropped and recorded automatically, whatever its pool (owner, 2026-11-21).

### 3. `plan`: every draw, no audio

`plan/<source>.parquet` has one row per sample and resolves every random draw, using `seed = blake2(global_seed, plan_version, sample_id)` and never a running sequence, so adding a source does not change another sample's seed. Its split, and through it the pools its noise, RIR and talkers come from, and its tier flags can change through the re-split and the tiers below.
Shards are numbered per source, split and tier, `<source>/<split>/<tier>/<n>`, in rank order (`assign_shards`).
The tier of a shard is the smallest that holds its rows: `small` if `in_small`, else `medium` if `in_medium`, else `big`.
Running it prints hours and bytes per source, split and condition.
The full `plan` runs on the workstation (owner, 2026-11-24): a clip-level sizes pass, measured 2026-11-24, peaked at 16.7 GB RSS, and phobos has 18 GB (see Deferred).

**Sizes and the re-split (owner, 2026-11-24, [ADR 0018](../adr/0018-datasets.md#splits)).** Before any source is planned, `plan` measures the whole build and re-splits each language to roughly 80/10/10 of its sample hours (`RESPLIT_SHARES`), because the official dev and test of Common Voice and FLEURS have a fixed size per language (Catalan is 97/1/1 and Bulgarian 38/23/39 there). The re-split changes a clip's split before any row is drawn, so the noise, RIR and talker pools, which are per split, see the new one; the index tables are not touched and no new `index` or `align` run is needed.

- **Sizes pass.** A sample's length depends only on its clip, never on a draw, so sample hours are known before any row exists.
  `sample_sizes(cfg)` returns one row per sample of every source of `cfg`, after every rule `plan` applies (held-out and failing languages, drop by align, the speaker cap, `MIN_CLIP_N`, no speech frame, short and masked chunks).
  It is built by the same code as the rows (`_open_source` for the clips that survive, `_pieces` for their samples and `_lengths` for their lengths, shared with `draw_sample`), and a property test checks it against `clip_rows` for every kind of clip.
  The columns are `SAMPLE_SIZE_SCHEMA`: `source`, `language`, `speaker`, `clip_id`, `sample_id`, `split` (the index's), `treatment`, `rank` (of the sample id), `source_n` (the 16 kHz samples of source audio the sample is cut from), `duration` (the seconds of the sample) and `unit` (below).
  A repeated sample id stops the run.
  Timings are read only for the clips whose samples depend on them: every augmented clip, and an as-is clip above 30 s of a `split_over` source (AMI, CallHome, VoxPopuli), which counts as the chunks `plan` cuts it into.
  Every other clip is one sample, as long as the index says.
  `clip_sizes` adds that table up to one row per clip (`SIZE_SCHEMA`, with `samples`, `kept_h`, `sample_h` and `clip_rank`) for the re-split and the talker check.
  A reserved clip has no sample and is in neither table; `reserved_speakers` gives the (source, speaker, split) of every reserved clip of the index separately.
  Both tables come from public functions, so that a replay of the build outside git calls the same code.
- **Units.** What moves together is the `RESPLIT_UNIT` of the adapter: for Common Voice, MLS, SWC, VoxPopuli and Speech Commands the speaker ID of the source, across all its languages; for AMI the session (the first six characters of the meeting) merged with every session that shares a participant, by union-find, so no participant ends up in two splits; for CallHome the call. LibriVAD and VOiCES never move, because they carry LibriSpeech's benchmark speakers, and FLEURS never moves, because it has no speaker IDs; their hours count. A clip without a speaker (VoxPopuli `None`, Speech Commands background noise) never moves, and neither does a unit whose clips are in more than one split (a Common Voice ID in validation of one language and test of another, which [ADR 0018](../adr/0018-datasets.md#splits) tolerates).
- **Algorithm** (`dataset/resplit.py`, pure and deterministic, one pass). For each language in sorted order, with T its sample hours over every sample-producing clip of the build, fixed sources included, the targets are `share * T`. The units of the language that lie wholly in a split above its target are tried in the order of the salted rank of `resplit:<source>:<unit>` (then source and unit). A unit goes to the split below its target with the largest deficit in which it fits (ties: train, validation, test), and only if it overshoots no target on either side: its hours in the language are at most the deficit of the destination and at most the surplus of the split it leaves. A unit in several languages moves in all of them or in none, so the same must hold in every language it has clips in, with the totals at that moment; otherwise it is not moved and counted as blocked by another language. A unit whose speaker is reserved in any split never moves (a talker of one split must not be a foreground speaker of another; a reserved speaker is reserved in every language of its split). A destination is also refused, for an augmented source with a talker condition, when the donor source has no reserved clip in it (`TalkerPool.has`), so `plan` never stops half way. A refused best destination falls back to the next that fits, in the same order, and the unit stays only if none is left; it is then tried again at the next of its languages. The refusals of `resplit.json` count the units that did not move, each by its last refusal. Reserved clips and clips that `index` dropped never move.
- **`plan/resplit.json`** is written by every run, with the same content whichever sources the run plans: per language the target hours, the hours per split before and after, the hours and units moved; and for the build the units in all, moved, in more than one split (not moved), in several languages (all, moved, blocked by another language) and the refusals by reason. `resplit_sha256` there is the SHA-256 of the sorted list of moves, and each source's plan manifest records it too, beside `resplit` with the units, the clips and the hours moved in that source. `publish` refuses a source whose manifest digest differs from the one in `plan/resplit.json` (`PlanMismatch`, rerun plan): a run of one source rewrites `resplit.json`, and another source planned before holds the moves of the old one.
- **Tiers (ADR 0028 and ADR 0029).** After the re-split, `plan` applies the moves to the per-sample sizes (so `split` is the one the rows will have) and calls `select_tiers` once over them, for every source of the build (see [Tiers and Hugging Face](#tiers-and-hugging-face) for the rules).
  The selection runs before the draw and before `max_samples`, on the columns it needs only (`SIZES_COLUMNS`).
  It returns `sample_id`, `in_small` and `in_medium` for every sample, and `plan` sets both flags on every row by a join on `sample_id` (`draw_sample` knows no tier and leaves both null).
  A plan row without flags, or with two lines of flags, stops the run. So does a plan row whose `source_n` or `duration` differs from its sized sample's, and a sized sample that the draw never made. Before any row is drawn, a competing-talker condition with `room_p` 0 stops it too, because the talker needs an RIR.
  `plan/tiers.json` is written beside `resplit.json`, and each plan manifest records `tiers_sha256` and the `tiers` counts of its rows.
  Each frame of at most 50,000 rows is joined with the flags of its own source, so no second copy of the whole plan is held.
- **Every source of the build is read.** The re-split and the tiers are functions of the index tables and timings of every source of `cfg`, whatever `--source` selects, so `plan --source X` needs the index of every source (a missing one stops the run before anything is written: run `dataset index` for it), refuses a stale cap in any non-MFA index, enforces the release of every MFA source's tables, and reads the Common Voice (donor) index for the talker pool of every augmented source. The rows and flags of a source stay the same whichever sources are planned with it.

- `max_samples` (a `BuildConfig` field, not a command line option; the slice sets 500) keeps the lowest ranks over the union of the sources of one run; each source's file holds its part. A run with no `--source` is exactly the global plan cut at `max_samples`. A run with `--source` cuts that source alone, so per-source runs each take up to `max_samples`, not `max_samples` in all. A per-source cut derived from the global rank order is not built (`plan` is fast).
  It cuts after the tier selection, so every row it keeps has its flags in the whole build.
- A `quality_bar` in the build configuration makes `plan` drop the clips of a source and language that fail the failure rule and record them as `failed_languages` in the source's plan manifest, next to `uncalibrated_languages` (too few clips to calibrate), so no language is dropped silently. Under a bar `plan` also refuses a source whose index has a language that the align manifest does not judge (`languages`) and that is not held out, so a language whose lane never began, or died before it wrote anything, stops the plan instead of leaving as `not_aligned`; `align-release` applies the same rule. A bar with an unset threshold is refused. The `full` configuration carries the owner's bar; `slice` has none, and its manifest records `failure_rule: not applied: no quality bar set`.
- Languages in `held_out`, and those of the source in `held_out_pairs` (`BuildConfig.held_for`), are never planned. Their clips stay in the index and are counted as `held_out_language` in the source's plan manifest, which also records `held_out_languages` (code to reason) and, while any language is held out, `held_out_note`: held-out languages still donate talkers, as babble, SSN and competing talkers for other languages, because a hold is about label quality and talker audio needs no labels, so every other row stays as it was.
- `BuildConfig.alignment_release` (`None` until the Hugging Face release exists) is the release hash that `plan` enforces for the MFA sources of the build (the re-split reads all their tables, whichever sources the run plans), ahead of everything else under the source locks: `words/release.json` must list exactly that hash, and every released file of those sources must be on disk with its released SHA-256, with no further file of a released kind beside them. Any changed, missing or extra file stops the run with the paths named (exit status 1, nothing written). Each table is streamed through SHA-256, at most 8 at a time, before it is read, and before the plan is written the released files are listed and stat'ed again (size and modification time): a file added, removed or rewritten since the check stops the run, because the hash and the plan would describe different tables. That re-check also runs without a configured release. The field enters `config_hash` when set; a build without one hashes as before. The plan manifest of an MFA source records `alignment_release`: `enforced`, `release_sha256` (the configured hash, null when none), `read_sha256` (the digest of the files this run read, which is the release hash when a release is enforced) and the `sources` and file count read. Without a configured release `enforced` is false and only the re-check that the tables did not change while planning runs.
- FLEURS reads the Common Voice index for its talkers (`talker_donors`), so that index must exist. Every (source, split) of the run with a planned row, in the splits after the re-split, must have a reserved clip of its donor to draw from, checked before any source is planned.
- `plan` caps each speaker of an MFA source at 8 h over the clips that kept a timing (see the cap rule under [`align`](#2-align-labels-as-intervals)), and refuses, before any source is planned, a non-MFA source of the build (not only of the run) whose index manifest records another `speaker_cap_hours` or none, because `index` applied that source's cap and `plan` cannot redo it (a source with `speakers: 0`, CallHome, was capped at nothing and is exempt). The plan manifest records the cap it used as `speaker_cap_hours`.
- `plan` leaves out every clip under 512 samples (32 ms at 16 kHz) of every source (owner, 2026-11-24) and counts them as `short_clips` in the source's plan manifest, a reason of their own next to `reserved`, `without_sample` and the others; `report` prints the count under the source. Samples are counted at 16 kHz whatever the rate of the clip's file, because `source_n` and `total_n` are 16 kHz samples and `construct` decodes every clip to 16 kHz before the chain: a clip is too short when `round(duration_s * 16000) < 512`, so an 8 kHz clip needs 256 samples of its own. The floor is the STFT window of `channel.suppress` (512) and, below it, the 28 samples that `channel.handset` (`sosfiltfilt`) needs; with it `construct` never sees a clip it cannot filter. The test is on the whole clip before cutting: a chunk of a long clip has at least 200 ms of speech, so no chunk is shorter. For an MFA source the test runs before the speaker cap, so a short clip uses none of a speaker's allowance and is counted once; a non-MFA source is capped in `index`, where a short clip still counts at most its 32 ms towards the cap, which is accepted. A reserved clip is counted as reserved and is not tested, since it is no sample.

### 4. `construct`: a pure function of the plan

`construct_sample(plan_row, raw_data) -> (flac_bytes, labels)`, for `augmented` rows only. As-is rows skip this stage.

- One source per run (or several one after another), one worker per shard, 11 on the workstation, each writing a local uncompressed tar plus a fragment Parquet with offsets and labels, verifying them, copying to `<name>.<pid>.tmp` beside each destination on the share, then `os.replace`. The pid keeps an orphan worker of a killed run from sharing a tmp file with a rerun; the orphan's `*.<pid>.tmp` files (up to about 1 GB each) stay until deleted by hand, which is safe when no construct runs.
- `construct --tier {small,medium,big}` builds the unfinished shards of the named tier and of the smaller ones, in the plan's rank order; the default, `big`, builds every shard.
  The tier is not build state: the fragments manifest does not record it, and a later run with a larger tier only adds shards.
  As-is rows have no shard, so the option does not reach them.
  A change of plan or config means every shard is built again (see the fragments manifest below), so defining Large later rebuilds Small and Medium, and Large is decided before Big is built (owner, 2026-11-27).
- A shard is done when its tar, fragment and sidecar SHA-256 exist and the tar has the size that its fragment's last pointer (`byte_offset + byte_length`) implies for a tar written by `tarfile` (the data padded to a 512-byte block, two zero blocks, padded to a 10240-byte record). The fragment is renamed into place last, so a fragment means a written shard; a tar without one, or cut short by a kill or a full share, is rebuilt. `publish` and `report` judge a shard by the same rule (`construct._is_finished`), and `publish` refuses a finished shard whose fragment rows plus the lines of its `.failures.jsonl` are not as many as the plan's rows of that shard; it compares counts, not sample ids.
- Before each shard starts, free space is checked against estimated shard size plus the estimates of the shards other runs have in flight, plus a 50 GB margin, and the run stops cleanly if short. Each running construct records the estimate of the shard it is writing next to its lock. A re-run continues.
- Train shards are started in rank order, so a stop for space leaves a clean prefix. A failed worker can leave a hole, because shards after it may finish; a re-run fills it.
- Labels are rasterised from the audio produced, never from file metadata, because real Common Voice MP3s without a Xing header overstate their length by 5.6 to 7.5 ms.
- A row fails if its source is damaged, if the decode is more than 160 samples (one 10 ms frame) from `source_n`, if its RMS over the word union at G = 0 is under −70 dBFS, if a talker span it reads (babble, competing segment or the LPC fit of SSN) has an RMS under −70 dBFS and so has every spare planned for that read (the same floor, owner, 2026-11-24; the spare reads, owner, 2026-12-01), or if its noise is digital silence under the words. A failing row is retried once, then left out and logged to `fragments/<source>/<split>/<tier>/<n>.failures.jsonl`.
- After the second failure `construct` reads one byte of every file the row reads, and an `OSError` from that read (a file that cannot be opened or read) means the share is failing, not the clip, and aborts the run; an empty file raises nothing, so that row fails and is logged.
- A shard with more than one failed row, and over 5% of its rows failed, aborts without publishing, so a re-run rebuilds it. One failed row is always within the share, so a short tail shard whose only clip never decodes still finishes: a one-row shard then holds no sample and is published empty.
- The plan manifest records the SHA-256 of its source's plan file as `plan_sha256`, hashed after the file is written. Before it builds or resumes anything, `construct` hashes the plan bytes it reads and refuses a plan whose file does not match the recorded hash, and a manifest that records none (a plan made before the field existed), with `plan` to be run again; nothing is written. The same hash then goes into the fragments manifest. `publish` makes the same comparison for every source, as-is sources too, which have no fragments to compare with.
- `fragments/<source>/manifest.json` records the plan version, global seed, plan SHA-256, ffmpeg version and flags and the config hash. A re-run of that source with any of them changed is refused, and so are shards with no manifest; sources may differ from each other. A completed run adds `n_failed`, also logged as a warning: the total over every shard of the source that has a failures file, whatever the tier of the run. It also records `commit`, `commit_dirty` and `commit_changes` (see the provenance rule above). `construct` refuses, before it builds anything, an ffmpeg whose version is not the one `dataset/codec_delays.json` was measured with, because the labels are shifted by those delays; the table's `build` line names the slim ffmpeg 8.1.3 of the dev shell (`ffmpegFor` in `flake.nix`), on which the codec tests reproduce every committed measurement.

### 5. `publish`, `verify` and `report`

`publish` merges the fragments and as-is rows of each selected source into `<source>-train.parquet`, `<source>-validation.parquet` and `<source>-test.parquet` (none for a split without rows), writes `<source>-index.parquet` and `manifests/<source>.json`, and then regenerates `README.md` and `manifest.json` from every `manifests/<source>.json`.
The build lock `publish-<build>` is held while `publish` writes one source's files and manifest and while the shared `README.md` and `manifest.json` are regenerated, so two publishes of different sources serialise there, and a regeneration never sees the files of a source without its manifest and reports it as incomplete. It is waited for up to 15 minutes, since writing the files of the largest source takes minutes at the full build. Both shared files are written atomically.
A crash between a source's publish and the regeneration leaves a consistent state that the next `publish` repairs, and that `verify` reports.
`publish` chooses no tier: it carries the `in_small` and `in_medium` of the plan.
The talker licences and the talkers' raw-source hashes it lists are those of the reads `construct` took (`talker_used`), so a spare that was mixed in is listed and a silent primary that was not is left out (owner, 2026-12-01).
It refuses a plan whose manifest records no `resplit_sha256` or `tiers_sha256`, or another one than `plan/resplit.json` and `plan/tiers.json` hold now (`PlanMismatch`, rerun plan: a run of one source rewrites both files, and another source planned before holds the old moves or the old tiers), and copies both digests into the source manifest.
A source missing planned shards (a planned shard that is not done by the rule above) is marked `state: interim` in its manifest; the tar of a shard that is not done is reported as an orphan and not published.
Every source manifest's `complete_tiers` names the tiers that miss no shard of their own or of a smaller tier, so a reader knows that Medium is whole while Big is not.
As-is rows are published whatever their tier, so a source whose plan has only as-is rows holds every tier.
`publish` skips with a warning, writing no file and no manifest, a source that has no as-is row and no fragment, was never published, and has a fragments manifest that records the current plan: `construct` ran on that plan and built no shard of it, as a run to a tier below those of all its rows does.
In every other case a plan with rows of which none can be published is an error (`nothing to publish`).
`verify --source` checks one dataset; with no `--source` it checks every published source and the shared files.
`verify` only checks and never deletes. It raises `VerifyError` once, after every check, with every problem found (a source whose files cannot be read is one problem and the others go on), and a problem names the command that repairs it where one exists: a tar that fails its sidecar SHA-256 is reported with the fragment to delete before a re-run of `construct`. The problems are grouped by kind and source with a count each, and only the first few of a kind are listed, so many problems of one kind never hide another. A run on a correct build exits 0.
Besides the checks below it scans the build directory for split files with no `manifests/<source>.json` (with or without `--source`, and including those `incomplete_sources` already lists); compares each source's sample counts per split with its manifest; and, for the shared files, checks that `manifest.json` and `README.md` list exactly the sources with a manifest (the README's configs and the `all` files, split by split), that the merged licence table of `manifest.json` equals the union of the source manifests, and that every published source carries the same `resplit_sha256` and the same `tiers_sha256` in its manifest (a source planned alone after another source's align or index changed would stay published under the old moves or the old tiers; a manifest with none is a problem; checked over all published sources whichever `--source` is given).
For the tiers `verify` checks what published rows can show (`_check_tiers`, `_check_tier_hours` and `_check_planned_sources`).
The name in brackets is that of the problem it reports.

- `in_small` and `in_medium` are never null or missing, in a split file or in the index file (`rows without in_small or in_medium`).
  The other flag and hour checks of that source need both and are then skipped.
- A row in Small is in Medium (`in_small without in_medium`).
- An English row in a tier is in a source that `TIER_SOURCES` names for `en` (`English tier row not LibriVAD`).
- No row of a language that `plan/tiers.json` leaves out has a flag (`tier row of an excluded language`).
- For each tier in the source manifest's `complete_tiers`, each language and split of the source has the sample hours of `tiers.json` to 0.001 h, compared in both directions (`tier hours differ from tiers.json`).
  The hours are those of the published flagged rows plus the flagged rows `construct` left out, which the failures files name.
  A plan with `max_samples` is not compared, because it cuts rows after `tiers.json` counted them.
  A source whose manifest records another `tiers_sha256` than `tiers.json` is not compared either: that is the problem (`tier selection differs from tiers.json`).
- `verify` reads `plan/tiers.json` on every run, whether or not a manifest records a `tiers_sha256`, and it must be readable and hold `languages` and `rows` (`tiers.json unreadable`).
  Without a readable `tiers.json`, the language and hour checks are skipped, and the check of unpublished sources sees no tier rows.
- Without `--source`, a source of the build with no `manifests/<source>.json` must not let a tier read as whole (`planned source not published`).
  It is a problem if `tiers.json` gives it a tier row, or if every published manifest's `complete_tiers` holds `big`, unless its plan has no row.
  So a full `verify` after `publish --source X` reports the other sources that are not published yet and that have a tier row, and, if every published source is complete to Big, every other one whose plan has a row.
  Because `tiers.json` counts rows before `max_samples` cuts, on a plan with `max_samples` this can report a source whose plan keeps no tier row.
- The index check also compares the flags of the index file with those of the split files.

The samples of one clip may differ in their flags, because a tier takes rows.
`verify` cannot check which rows a tier took; the tests of `select_tiers` cover the choice, and `plan/tiers.json` reports it.
`verify` holds the construct lock of each source it checks and not the build lock `publish` takes, so a run that overlaps a `publish` can report a failure that is not there: run it again.
It checks: sidecar hashes, every pointer resolves, every constructed row decodes and sits in its tar under the name of its sample, as-is rows decode on a seeded sample of up to 200 per source (decoding every raw file over SMB would take weeks), label length against audio length on all constructed rows and on that sample, one index row per sample, speech ratio and condition shares per source and split, a speech ratio between 0 and 1 and no speech label in a row whose ratio is 0 (the words and the gap rule are not published, so no finer relation can be checked), RIR rooms, DEMAND scenes, WHAM! folders and reserved talker files each in one split (a talker file is the one each read took, `talker_used`; that the talker reads of each constructed row, primaries and spares, are the plan's, and that `talker_used` names one of them for each read, is checked too, owner, 2026-12-01; MUSAN is shared on purpose; a RIR outside `index.tsv` counts as a room of its own), and speakers disjoint between splits where ADR 0018 says they can be: a speaker is a source, a language and a speaker ID ([speaker identity](../adr/0018-datasets.md#speaker-identity)), so the same ID in another language is another speaker. Common Voice and MLS are also checked as their adapters build them: a train speaker may not be in validation or test in any language, and the same ID in validation and test of two languages is not a problem but a counted note, shown by `verify` and in `report.md`: `same ID in two languages across validation and test: N`. The same ID in validation and test of one language is a problem (Common Voice `zh-HK` and `yue` are both `yue`; owner, 2026-11-18). `verify` checks each source on its own, so the rule that LibriSpeech, LibriVAD and VOiCES count as one dataset is not verified; the adapters keep it (the VOiCES splits follow the LibriSpeech sets).

`report` writes `work/<name>/report.md`, the Markdown the owner reads at the checkpoint. It starts by naming its selection (all of the build, or the chosen sources with a note that the totals cover only those), then gives one section per selected source and a totals section with hours and bytes against free space, throughput, the quality bar and the MFA gate.
Each source's built share is counted from its finished shards, in whole percent rounded down so that only a finished source reads 100, with built and planned hours and bytes per split, so an interim mix after a full share is visible.
Its quality bar section judges by the build's own bar, which the `full` configuration carries, or else by the same bar marked as a proposal, and says which; it lists the languages the plan held out, with the reason and how many clips that left out.
The `verify` section runs `run_verify` over the published sources among the selection, with the shared files only when no `--source` was given, and prints its problems if it fails; an input that does not exist yet prints `pending:` with the command that produces it.

### Labels

Where each source's labels come from:

| Source | Labels |
| --- | --- |
| Common Voice, MLS, FLEURS, VoxPopuli | MFA with pretrained models ([ADR 0025](../adr/0025-alignment-labelling.md)); VoxPopuli `invalid` rows dropped and its clips exempt from the first-20-ms drop rule, because they start at the upstream VAD onset (owner, 2026-11-13); rows with `speaker_id` `None` kept, train only |
| SWC | its own word alignments; never-aligned stretches masked |
| LibriVAD | its own labels, MFA alignments of LibriSpeech (owner, 2026-11-04), used as they are: per-sample `int16` reduced to 10 ms by majority (proposed, without the gap rule) |
| AMI, individual headsets | manual word timings; crosstalk of other participants is non-speech; vocal sounds (laughter, coughs) are non-speech (owner, 2026-11-03) |
| CallHome | turns as given: the union of both sides is speech, so overlapping turns count as speech (proposed); ±0.25 s masked around every turn boundary of either side (owner, 2026-11-03) |
| Speech Commands | the single word aligned with MFA, exempt from the speaking-rate and first-20-ms drop rules (owner, 2026-11-06); the background-noise clips (0.11 h) are non-speech |
| VOiCES | the LibriSpeech source alignments of Zenodo 2619474 (CC BY 4.0, 1.7 GB), shifted by the measured delay (owner, 2026-11-04); they label VOiCES and the `test-clean` benchmark only (owner, 2026-11-04) |

- The gap rule of [ADR 0022](../adr/0022-frame-labels.md) applies to sources with word or phone timings; turn-based sources (CallHome, and Simsamu as a benchmark) use their turns as given (owner, 2026-11-04).
- The dominant-speaker task of ADR 0022 applies to every source, except as left open for overlapping CallHome turns.
- Masked frames are a third frame class that the loss ignores ([ADR 0013](../adr/0013-bce-loss.md)) (owner, 2026-11-04).
- The drop rules of ADR 0025 apply per language and source.

How the labels are computed:

- All label logic runs on integer-millisecond intervals and rasterises last: `rasterise(speech_ms, mask_ms, n_samples, shift_ms) -> frames`, with `round(n_samples / 160)` frames so the label length matches the audio; `round` is Python's, which rounds a half frame to the even count (1,680 samples are 10.5 frames and give 10, 1,840 give 12). `labels.frame_count` makes the call for `rasterise` and for the length checks of `construct` and `verify`, and the LibriVAD adapter makes the same `round` itself when it reduces its per-sample labels to frames. G is applied earlier by `apply_gap_rule`. Seconds are converted with `round(s * 1000)`; floats are rejected.
- A frame is masked if any mask covers it; otherwise it takes the majority class.
- G = 200 ms (owner, 2026-11-06), applied only at rasterisation, so a change of G never reruns MFA.
- Audio decisions, such as the 20% coverage drop, padding to 33% and the foreground side of the TIR (its speech-active samples, see [Acoustic mix](#acoustic-mix-augmented-sources)), use the word union at G = 0, so a G ablation changes labels and leaves audio bytes identical.
- Shifts apply in order: padding offset, then codec delay. RIRs are peak-aligned to zero, so reverberation adds no shift.
- The reverb tail after speech offset is non-speech (owner, 2026-11-06).
- LibriVAD labels are used as they are, without the gap rule (proposal).
- Overlapping CallHome turns count as speech (proposal).

### Sample cutting

| Source | Cut |
| --- | --- |
| Common Voice, FLEURS | one clip, one sample, padded |
| MLS, SWC | split at word gaps longer than G into chunks of at most 6.6 s speech, each padded to 10 to 20 s |
| VoxPopuli | as annotated; above 30 s split at gaps; not padded |
| AMI, CallHome | cut at non-speech gaps to at most 30 s; not padded. A sample runs longer only where speech crosses the limit (a word, or overlapping turns in CallHome) or a last piece under 1 s joins the one before |
| Speech Commands | one clip, one sample; not padded |
| VOiCES | whole wav, every re-recording with speech; distractor-only noise files not used |
| LibriVAD `medium` | every generated wav with speech, one row each; each utterance appears 54 times by design |

- "Every" is after `index`: a non-MFA source loses its clips with no speech (`no_aligned_word`) and is capped at 8 h of speech per speaker there, see [`align`](#2-align-labels-as-intervals), and some adapters drop rows of their own, see [`index`](#1-index-what-clips-exist).

- A stretch still over 6.6 s of speech has no gap longer than G, so it is split between two words where the budget would overflow, at that gap's midpoint with no margin. A last piece under 1 s is evened with the one before it. Only a single word over the limit stays whole.
- Such a cut can sit on a label edge, which is accepted because noise or dither covers the whole sample.
- A chunk also ends where its span would pass 20 s, so a total above 20 s comes only from a stretch that cannot be cut.
- A chunk with under 200 ms of speech yields no sample and is counted in the plan manifest.
- Cutting uses G = 200 ms whatever G the labels use, so a G ablation leaves audio bytes identical.
- AMI and CallHome windows keep their own speech ratio.

### Acoustic mix, augmented sources

Common Voice, MLS, FLEURS and SWC.
As-is sources skip this and the stored channel chain.

- **Padding:** to about 33% speech (owner, 2026-11-06; Kretzschmar 2023: best at 33%, overfitting at 50%). Common Voice's natural clip edges count towards it. Speech goes at a random offset, in one block.
- **Clean padding:** Gaussian dither at −90 to −70 dBFS, so the model cannot detect digital silence.

| Condition | Share | Source |
| --- | --- | --- |
| Clean | 15% | |
| Competing talker | 15% | ADR 0022: reserved speakers, 1 to 3 segments covering 10 to 50% of the sample, TIR 0 to 15 dB, each with an RIR of the sample's split and a random low-pass from 1 to 4 kHz |
| Babble | 70/9 % | 6 energy-normalised talkers summed, as LibriVAD; same language, from reserved speakers of the sample's own split never used as foreground (owner, 2026-11-04); Japanese and Mandarin: same language with p = 0.5, any language otherwise (owner, 2026-11-03) |
| SSN | 70/9 % | Gaussian white noise through a 12th-order LPC all-pole filter fitted to one reserved speaker, as LibriVAD |
| City | 70/9 % | WHAM!, `tr` train, `cv` validation, `tt` test, one random channel per draw |
| Domestic, Nature, Office, Public, Street, Transport | 70/9 % each | DEMAND scenes by first letter (D, N, O, P, S, T), as LibriVAD, three scenes per category, one per split; a draw takes the scene of the sample's split and any of its 16 channels (owner, 2026-11-18) |

- Categories are LibriVAD's 9 plus clean and competing talker (owner, 2026-11-06). Music is not used (owner, 2026-11-06).
- DEMAND is split by scene, because the 16 channels of a scene are one recording (owner, 2026-11-18). They are one microphone array recording the same 300 s, so a channel split, which LibriVAD uses, puts the same events in train, validation and test. The committed table, `DEMAND_SCENE_SPLIT` in `dataset/noise.py`, gives train / validation / test: Domestic DWASHING / DKITCHEN / DLIVING; Nature NFIELD / NPARK / NRIVER; Office OHALLWAY / OOFFICE / OMEETING; Public PCAFETER / PRESTO / PSTATION; Street SPSQUARE / STRAFFIC / SCAFE; Transport TCAR / TBUS / TMETRO. The table was fixed before any result existed: the scenes of a category are ranked once on a hash of their names, and no hash is taken at run time. A category with fewer scenes would give three scenes one each, two scenes validation and test, and one scene test only; none does, since SCAFE gives Street its third scene. A pool whose tree lacks the scene of a category and split refuses to draw. The rulings leave these stated limits (owner, 2026-11-18): MUSAN's 9.7 minutes are seen noise in every split (MUSAN's share of a category's noise draws is Nature 46.8%, Street 29.5%, Transport 21.5%, Public 20.4%, Domestic 9.8% and Office 0%, about 21% of the draws of the six DEMAND categories in every split (owner, 2026-11-20)); LibriVAD `medium` train, which every tier takes rows of (ADR 0028), holds channels 1 to 12 of every scene.
  So the DEMAND noise that Test-broad draws from the six test scenes is seen noise for Big, which trains on all of LibriVAD `medium` train (ADR 0020, "Noise in the test audio").
  Small and Medium train on a part of it whose scene coverage is not measured.
  Picovoice is partly seen noise (the table trains on DWASHING, NFIELD, OHALLWAY and TCAR); the train DEMAND noise is 6 scenes, 30 minutes of distinct audio.
- Noise comes from our pools, not LibriVAD's noise files (owner, 2026-11-06).
- MUSAN noise files are sorted into the 9 categories by keyword (owner, 2026-11-06), to add variety to the thin DEMAND categories. A committed table, `dataset/musan_noise_categories.tsv`, holds the result of a one-time keyword pass plus manual review; files that fit no category are listed there as unused. Its licences come from the existing `sources/musan/musan_licences.tsv`. The 843 `free-sound` files carry no title, so they are unused; the sort covers the 87 titled `sound-bible` files, 32 of which fit a category: about 9.7 minutes of the 6.2 h, none of it Office. Isolated events, telephony signalling and sound effects are unused. A category draws the DEMAND scene of the sample's split or a MUSAN file in proportion to its duration, and MUSAN contributes noise only, in one pool shared by all splits (owner, 2026-11-03, 2026-11-04).
- MUSAN music is not used.
- **SNR:** uniform over {−5, 0, 5, 10, 15, 20} dB (owner, 2026-11-06, LibriVAD's grid).
- **Reserved talkers:** babble, SSN and the competing talker draw from the reserved clips of the row's own source, in the sample's own split, so which sources a run plans changes no draw of a row (the `shard` column and a `max_samples` cut aside, see [Pipeline](#pipeline)), and adding a source to the configuration can move another source's rows through the re-split and the tiers (the plan, re-split and tier digests of [3](#3-plan-every-draw-no-audio), [4](#4-construct-a-pure-function-of-the-plan) and [5](#5-publish-verify-and-report) guard it). FLEURS reserves nothing and takes its talkers from a declared donor source (`talker_donors`, Common Voice); a build with FLEURS talkers and no donor refuses to plan. A talker is a whole file (`offset_s = 0`), so a read never leaks the other speakers of a recording; AMI, VoxPopuli and CallHome clips are not used, and LibriVAD and VOiCES reserve none. A language with fewer than `babble_min_speakers` speakers in the source (counted over its whole index, all splits, reserved or not) draws from every language of the source and split, and Japanese and Mandarin (`ja`, `zh`, `zh-TW`) do so half the time. If the same-language reserved clips of the split hold fewer speakers than are drawn, the rest come from every language. Talkers are different speakers where the pool has them, then different clips; a clip shorter than the sample repeats. The competing talker follows the same pool rules (ADR 0022 only asks for speakers disjoint from the foreground). Babble energy-normalises each talker over its whole span, pauses included, because reserved clips are not aligned.
- **Spare talker reads (owner, 2026-12-01):** reserved clips are never aligned, so a talker span can fall into the padding or a pause of its clip.
  `plan` records for every talker read an ordered list of up to 3 spare reads (`TALKER_SPARES` in `dataset/config.py`, which `config_hash` counts, so a plan or a shard from before the rule is refused).
  A spare is a reserved clip drawn from the same donor source under the same language and split rules as the primaries, with its own offset over the span of its read.
  The half-the-time choice of `ja`, `zh` and `zh-TW` between the row's own language and every language is made once per sample: the spares take the choice of the sample's primaries, not one of their own.
  The primaries and spares of a sample are all different clips, and different speakers where the pool has them; a pool too small for that gives fewer spares, down to none.
  The spares come from an RNG stream of their own (`default_rng([seed, 11])`), drawn last, so every primary read, every other column and every tier is as without them.
  `construct` reads the primary, and if that span is under −70 dBFS RMS it reads the spares in order and takes the first that is not.
  Only silence falls back: a file that does not decode or gives no audio, the primary or a spare, fails the row as before.
  A read whose primary and spares are all under the floor fails its row, with the primary's error.
  The published Medium leaves out 21 of its 191,130 rows, 4 of them Small rows (Common Voice 1, SWC 3): 2 Common Voice rows (cs, ba) whose primary and spare talker reads are all under the floor, and 19 SWC rows from decode errors in 5 OGG files.
- **TIR (owner, 2026-11-10):** the foreground RMS over the speech-active samples against the talker RMS over the samples its segments cover, so the level of the talker does not fall with the coverage; measured over the active frames alone it would. Coverage is the union of the segments over the whole sample (the sample is the padded utterance), 10 to 50%. Segments do not overlap, last at least 200 ms and fade in and out over 10 ms; a sample under 0.4 s has no competing talker and is planned clean. A competing row gets dither like a clean one, since the talker leaves most of the padding silent.
- SNR is computed from speech RMS over speech-active frames and noise RMS over the same span, then applied to the noise over the whole sample.
- **Common Voice baseline:** WADA-SNR on each clip estimates its speech power, and `baseline_snr_db` is recorded. Only the speech share `snr / (1 + snr)` of the power over the words counts as speech when the SNR and the TIR are set. WADA-SNR is the only SNR estimate (owner, 2026-12-01).
- **Transients:** synthetic clicks and DTMF only (owner, 2026-11-06), p = 0.3, peak ratio 0 to −18 dB relative to the peak of the mix. They are overlaid on the acoustic mix, so the chain treats them like the rest, and `protect_peak` follows the chain, before the stored codec leg, which runs last. Typing and handling noise are left out.

### Stored channel chain, augmented sources

| Step | p | Values |
| --- | --- | --- |
| Room | 0.5 | real RIRs: BUT ReverbDB (CC BY 4.0, 9.3 GB archive) and OpenSLR 28 (Apache-2.0 on its page, with RWCP's research and development term kept, 1.3 GB) (owner, 2026-11-06); the 25 physical rooms split by hash of the room, 21/2/2, at least two each in validation and test; peak aligned to zero. The rooms are BUT's 9 and 16 of OpenSLR 28's real RIRs from the committed table `sources/rirs/openslr28_rooms.tsv`, which merges the variants of one room. A draw picks the room of the sample's split uniformly first, then one of its RIRs, so the RIRs of a room with few of them repeat more often |
| Handset | 0.7 | high-pass 100 to 300 Hz, low-pass 3.4 to 7 kHz, two peaks ±6 dB |
| AGC | 0.5 | target −26 to −16 dBFS, attack 5 to 20 ms, release 100 to 500 ms; the output is limited to a peak of 1.0 with a 5 ms look-ahead gain dip, so an onset after a quiet stretch does not make `protect_peak` scale the whole sample down |
| Soft clipping | 0.15 | drive 3 to 12 dB |
| Noise suppression | 0.3 | Wiener or spectral subtraction with scipy |

Stored codec leg:

| Codec | Share | Bitrate | Path |
| --- | --- | --- | --- |
| None | 40% | | `band = wide` |
| G.722 | 30% | 64 kbit/s | ffmpeg, `band = wide` |
| AMR-WB | 15% | 6.6 to 23.85 kbit/s | ffmpeg, `band = wide` |
| Opus | 5% | 12 to 32 kbit/s | ffmpeg, `band = wide` |
| AMR-NB | 10% | 4.75 to 12.2 kbit/s | decimate, ffmpeg, interpolate, `band = narrow_leg` |

- Each codec's delay is measured once by cross-correlation and stored as a fixed table (ADR 0021). Labels use it.
- ffmpeg runs as a subprocess, about 50 to 110 ms per 10 s sample as measured for G.722 and Opus.
- EVS is left out until its licence is checked; ADR 0021 allows that.

### Train-time narrowband

A training with packet loss (off by default) calls `apply_channel` (`dataset/packet_loss.py`), which is the step below with packet loss and concealment and also returns the frames that training ignores; validation, test and a training without it call the step below alone. A training can also put line settings in front of the step (`train/line.py`), leave the step out (`--no-phone-line`), or draw a random loudness for every sample as the last step (`--loudness`) ([ADR 0021](../adr/0021-telephone-channel-simulation.md), proposed). It can also give narrowband samples the band above 4 kHz of other upsampling filters than ours, behind the step and in front of the loudness (`--upsampling`, off by default: owner, 2026-12-27, [ADR 0021](../adr/0021-telephone-channel-simulation.md)).
Packets are lost from decoded audio, which is exact for G.711 only; the ADR names what that leaves out for G.722 and the stored codec legs.

`dataset/narrowband.py` provides `apply_narrowband(audio, band, rng, p_narrow=0.35) -> audio` (owner, 2026-11-06):

| `band` | Behaviour |
| --- | --- |
| `wide` | with probability `p_narrow`: decimate, G.711, interpolate |
| `narrow_leg` | always: decimate, G.711, interpolate, because the AMR-NB caller leg always reaches the network through G.711 |
| `narrow_native` | nothing |

- `p_narrow` is a training parameter, default 0.35, so the gateway log query does not block construction.
- It applies to any `wide` sample, as-is sources included; `treatment` lets training exclude them.
- G.711 is A-law in 90% and μ-law in 10% of draws (ADR 0021).
- G.711 is a numpy lookup table in `training/`; the engine has no user for it, so it stays out of `openvad-core`.
- Delay: decimator and interpolator total 66 samples at 16 kHz (33 each, 4.125 ms, 0.4125 frames) at 67 taps, which rounds to 0 on the 10 ms grid. The function computes the shift from the coefficients, and a test asserts the result.
- Training draws randomly per sample. Validation and test use a seed derived from `sample_id`, so scoring is repeatable.

Scoring conditions over validation and test (owner, 2026-11-06):

| Condition | Processing | Purpose |
| --- | --- | --- |
| 16 kHz | stored audio | ADR 0020 |
| 8 kHz | decimate, interpolate; no G.711 | ADR 0020: bandwidth is the only variable |
| Telephone | decimate, G.711, interpolate | labelled third condition: the target domain |
| Telephone with 5 % packet loss (proposed) | decimate, G.711, lose and conceal 20 ms packets, interpolate | ADR 0020: what packet loss costs |

When the benchmark harness renders the condition datasets (`render.py` and, for packet loss, `render_loss.py` in `benchmarking/bench/src/openvad_bench/`), it advances the output by the 66-sample (4.125 ms) round-trip lag and zero-pads the end so labels line up at 0-sample lag ([benchmark harness spec](benchmark-harness.md#condition-datasets)).

`narrow_leg` and `narrow_native` samples stay in every condition (in pooled numbers for now; per-`band` breakdowns are deferred in the [benchmark harness spec](benchmark-harness.md#deferred)).
`narrowband.py` therefore exposes a resample-only path as well as the G.711 path.
Scoring lives in `benchmarking/bench` ([benchmark harness spec](benchmark-harness.md)).

### Resampler

Fixed (owner, 2026-11-06).

- `openvad-core` gets a half-band decimator and interpolator: causal, linear-phase, 67 taps, at least 70 dB stopband, committed coefficients, explicit `mul_add` in canonical order, scalar tier only.
- `openvad-rs` exposes them on NumPy arrays through the `numpy` crate, because `Vec<f32>` from Python lists is too slow here.
- A committed script designs the coefficients, and the coefficient hash goes in `manifest.json`.
- Tests: frequency response against the stated stopband, group delay, known vectors, and a Python and Rust comparison at `1e-6`.
- 63 taps and 70 dB were starting values. Measured across 3500 to 4500 Hz: 63 taps reach only -69.6 dB, so the committed design has 67 taps, the smallest valid length (-73.3 dB, one-way group delay 33 samples at 16 kHz, DC gain 0.0019 dB above unity).

## Tools

### MFA in `tools/`

The owner wants the latest release, built from source from submodules (owner, 2026-11-06). The details, pins, build steps and licences are in `tools/README.md`.

- `tools/montreal-forced-aligner`: git submodule pinned to the tag of the latest release, v3.4.4. A new MFA version applies to new batches only ([ADR 0025](../adr/0025-alignment-labelling.md#aligner)). Never `main`, which is heading to 4.0 and removes the tokenisers.
- `tools/kaldi`: git submodule at a pinned commit, compiled as shared libraries into `tools/kaldi/dist` (the `KALDI_ROOT`) by `just build-mfa`.
- `tools/mfa` is a uv project of its own (fallback 1 below, taken because an editable path source on an unfetched submodule breaks `uv sync`). It holds the editable MFA, `kalpy-kaldi` built against `KALDI_ROOT`, and the packages MFA needs; `pynini` is built by the recipe with the conda-forge API patch that `kalpy-kaldi` needs. `just setup` and `uv sync --all-packages` work without the submodules, and `just mfa <args>` runs `mfa`.
- `initdb` and `pg_ctl` come from the system, from a PostgreSQL server with pgvector. They are a documented requirement.
- Target machine: the NixOS x86_64 workstation.

Facts from PyPI (2026-11-06): MFA is `py3-none-any`; `pynini` has a cp312 manylinux wheel; `kalpy-kaldi` is source only; `baumwelch` is not on PyPI, and the PyPI `ngram` looks like an unrelated package.
Both should be needed only for training models, not for aligning with pretrained ones. A build on macOS aligns with `german_mfa` without either (`tools/README.md`).

Fallbacks, tried in order if an MFA gate fails:

1. A separate uv project in `tools/mfa/`, if the sdist breaks the workspace `uv lock` or `uv sync`. Taken, because of the sync.
2. conda-forge `kaldi` as `KALDI_ROOT` only, if compiling Kaldi fails. This needs a note to the owner, since it is a second tool.

### New dependencies

- `training`: `polars`, `soundfile`, `scipy`; `datasets` only as a dev dependency, for the tests that load the published set through Hugging Face.
- `openvad-rs`: `numpy` crate.
- New fetchers: `just fetch rirs` for BUT ReverbDB and OpenSLR 28, and `just fetch librivad-val`, following the fetcher conventions of `sources/`.

## Delivery order

Each milestone ends in something runnable, and later ones build on it.

1. **Vertical slice:** SWC German, DEMAND, a few hundred samples, with the full chain (room, handset, AGC, soft clipping, suppression), the transients and every stored codec share (controller ruling, Tasks 18 and 19). Covers index, labels, plan, construct, publish, verify, and `load_dataset`. Measures FLAC ratio and throughput.
2. **Resampler and narrowband:** the filter, bindings, G.711, the train-time transform, and AMR-NB.
3. **MFA gate:** build it, then align a sample of English, German, Italian, Catalan, Japanese and Mandarin. Measures throughput and settles the model table. Gates are listed below.
4. **All adapters:** remaining sources and the MFA batches.
5. **Full chain:** all conditions, RIRs, reserved speakers, transients and all stored codecs.
6. **Owner checkpoint:** the owner reviews measured FLAC ratio, MFA throughput, quality bar results, gateway log numbers if available, and every proposal and placeholder. No full-scale run starts without this approval (owner, 2026-11-06). The `report` stage writes the checkpoint report from what the other stages left (owner, 2026-11-10).
7. **Full run:** freeze the plan after Common Voice ends, align, construct until the share is full, and report.

### Gates

| Gate | Pass | If it fails |
| --- | --- | --- |
| FLAC ratio on milestone 1 | measured | new size estimate goes to the checkpoint |
| MFA builds from the submodules | `mfa align` runs on German with a pretrained model | fallbacks above |
| `*_cv` models on MFA | the sample languages align | rule-based lexicon route, then the failure rule |
| Japanese and Mandarin tokenisers | clips align | failure rule |
| Quality bar | automatic bar and hand check reported | failure rule |
| MFA throughput, alignment alone | under 30 days for the full run | owner decides at the checkpoint whether to cut clips or wait |
| AMR through ffmpeg | round trip works with measured delay | drop AMR legs and report |

## Testing

Tests mirror the tree, with `training/tests/openvad_train/dataset/...`.

- Determinism: `construct_sample` twice gives identical bytes, and the draw of a sample does not depend on the other clips drawn beside it.
- Per-source plans: the plans of the sources of a fixture, run apart, equal the global plan of the same fixture except `shard`, with no `max_samples`, also when the re-split moved speakers, and every run writes the same `resplit.json`.
- Sizes: for random clips of every kind (augmented, cut into chunks with short and masked ones, as-is, as-is cut above 30 s, reserved, under `MIN_CLIP_N`) the sizes pass gives the sample ids, `source_n` and durations that `clip_rows` draws.
  `sample_sizes` matches the plan's rows, keeps the index's split, refuses a repeated sample id and asks for no timing of an as-is clip it does not cut.
  `clip_sizes` adds it up to one row per clip, and its totals equal the plan's per source and language.
- Re-split: a 97/1/1 language comes to about 80/10/10 and a 38/23/39 one moves validation and test into train; fixed rows count and never move; a unit larger than a deficit or a surplus stays; the moves do not depend on the order of the rows; a unit in two languages moves in both or neither; a clip without a speaker stays; AMI sessions merge by participant; a unit in two splits stays; a speaker reserved in any split never moves, and a source with no talker donor in a destination falls back to the next one; a language of one speaker moves nothing. After a plan that moved speakers, `verify`'s speaker checks pass, and fail when a speaker of two languages is left in two splits.
- Labels: gap rule, mask precedence, majority rule, padding and delay shifts on hand-made intervals.
- Audio and label alignment: an impulse at a known time survives padding and each codec at the expected frame, within one frame.
- Mix: measured SNR and TIR match the drawn value within 0.5 dB on synthetic signals.
- Shards: a killed worker leaves no partial shard visible, and a re-run skips finished shards.
  Shards are grouped by tier and numbered from 0 without holes in each source, split and tier.
  `construct --tier small` builds only the Small shards, a larger tier adds to them and leaves them untouched, an unknown tier is refused, and `n_failed` counts every built shard whatever the tier.
- Pointers: `load_audio` returns the same samples as the tar member or raw file, for each `audio_format`, and a broken pointer fails `verify`.
- Index: every sample once, with `in_small` and `in_medium` never null and equal to the split files'.
- Tiers (`select_tiers`, pure, on small sizes tables): water-filling with equal and short shares; a language at 10.0 kept h is in no tier and one just over is in them; the targets of each split; two sources share evenly, and a short one goes in whole while the other fills the rest; English takes LibriVAD only; speakers take turns, and a speaker's utterances all come before one repeats; a row without a speaker counts its clip as one; Small is a subset of Medium; a source whose quota holds no row is reported with none; another row order and other dtypes give the same flags and report, and the digest is that of the flag lines.
  In `plan`: the flags of the rows equal the selection over the sizes with the plan's splits; `max_samples`, small frames and a source planned alone keep the flags of the whole build; a row without flags, or with two lines of them, stops the run; `plan/tiers.json`, its digest and the manifest counts are written; and a source planned alone after another source changed keeps the old digest.
- Polars: the async read and write helpers round-trip `labels`, and a failed write leaves no visible file.
- Hugging Face: `load_dataset` on a small fixture gives the three splits with pointers and labels for one source and for `all`, and does not try to read the tars.
- Spare talker reads: every talker read gets up to 3 spares, reserved clips of the row's donor source and split with offsets inside the clip.
  The clips of a sample are all different, and different speakers where the pool has them; a small pool gives fewer spares and never repeats a clip.
  The spares of a `ja` sample take the any-language choice of its primaries.
  Every other plan column is the same with and without spares.
  For a silent competing, babble or SSN read `construct` takes the first spare that is not silence and records it in `talker_used`.
  It does not fall back on a file that does not decode, and a read whose spares are all silent too fails with the primary's error.
  `publish` lists the talker files that were read, and `verify` accepts a recorded spare, refuses an index outside the candidates and reads that differ from the plan's, and checks the talker files of the splits by the reads taken.
- Per-dataset runs, the cases the review focuses on:
  - Two publishes of different sources finishing at once leave a shared `README.md` and `manifest.json` that list both.
  - A source with no rows in a split gets no file for it, and its README config lists only its splits.
  - A missing shared `manifest.json` is rebuilt from the per-source manifests by the next `publish`, and `verify` flags shared files that miss a published source.
  - A split file without a source manifest is left out of the `all` config, recorded as `incomplete_sources` and reported by `verify`.
  - `publish` carries the plan's `in_small` and `in_medium` into every split file and the index, and records `resplit_sha256` and `tiers_sha256`, refusing a plan whose digests are not those of `plan/resplit.json` and `plan/tiers.json`.
    Its `complete_tiers` holds Small and Medium after `construct --tier medium`, and Small only with a Medium shard missing.
    It skips a source with no as-is row and no shard of the built tiers, and raises `nothing to publish` for one never constructed, planned again since `construct`, left with a fragment but no finished shard, or published before.
    `verify` finds a null or missing flag, a row in Small that is not in Medium, an index that differs from the split files, a tier row of an excluded language, an English tier row outside LibriVAD, tier hours that differ from `tiers.json` (construct failures count; a plan with `max_samples` and an incomplete tier are not compared), a source published under another tier selection than `tiers.json`, an unreadable `tiers.json`, a planned source that is not published, and sources published under different re-splits or tier selections.
    It accepts samples of one clip in different tiers, and a real plan constructed and published to Medium.
  - Two constructs near a full share: the second counts the first's shard in flight.
  - Publishing a new source leaves the other sources' files byte equal.
  - A `--source` that is not in the build configuration is refused, and a lock held on one source does not stop another.
- Split guards: benchmark paths raise, and LibriVAD val and test raise outside validation and test.
- Resampler: see above.
- No real data in tests. Fixtures are generated; the parity fixtures rule still holds.

## Known properties

Facts about the built set that the thesis states as limits (owner, 2026-11-10):

- A competing talker on a room row passes through its own RIR and then the room's, so it sounds more distant than its drawn TIR suggests (kept).
- MUSAN yields 32 of its 87 titled `sound-bible` files, 9.7 minutes, and no Office noise (accepted).

## Proposals to check

Items marked `(owner, ...)` or called the owner's choice are decided. The others are not owner decisions yet and are settled at the owner checkpoint at the latest, because they end up inside the audio.

1. Shares: the 70% left after clean and competing talker splits evenly over the 9 categories, so babble falls from 20% to about 8%.
2. WHAM! `tt` is City noise in the test split, as in LibriVAD, and it never trains; its use in Test-unseen-noise is settled when that set is built ([ADR 0020](../adr/0020-evaluation-benchmarks.md#own-test-set)).
3. Stored codec shares, `p_narrow` and all chain probabilities are placeholders.
4. CallHome stays at 16 kHz with its 8 kHz content, unchanged.
5. The Common Voice baseline uses WADA-SNR alone (owner, 2026-12-01).
6. DTX and CNG are deferred, since they need per-frame flags from the bitstream that are unverified through ffmpeg.
7. 5% of speakers are reserved, with a 50-speaker threshold (speakers of the language in its source) for borrowing babble from other languages.
8. Synthetic transients leave out typing and handling noise; this one is the owner's choice.
9. Babble is exactly 6 talkers and SSN uses 12th-order LPC, following the LibriVAD paper (arXiv 2512.17281).
10. SCAFE exists only at 48 kHz. `fetch demand` downloads it and downsamples it to 16 kHz with ffmpeg (ADR 0009; the ffmpeg and libswresample versions and the arguments are in the raw manifest), as LibriVAD does with librosa, so Street has three scenes like LibriVAD (owner, 2026-11-18).
11. Because LibriVAD's `medium` beat its `large` on its own test but `large` won on VOiCES, the checkpoint compares a shorter rank prefix of Big against the full one before headline results.
12. WADA-SNR saturates at its table ends on about half or more of sampled Common Voice clips, and the resulting correction to speech power is at most about 0.11 dB. `baseline_snr_db` is therefore informational.
13. SWC masks an inner gap of 2 s or more between aligned words, and a word longer than 5 s, because labels would otherwise disagree with the audio. Of 30 sampled unmasked gaps per length, speech-level audio was found in 23 over 10 s, 5 at 5 to 10 s, 3 at 2 to 5 s and 2 at 1 to 2 s; `swc/german/U-Bahn_Berlin#2@202340` has a 14,240 ms gap at speech level. Words over 5 s are mostly not speech, such as an 8,920 ms word at -63 dB and a 55,830 ms word. Masking is safe because padding supplies ample non-speech.
14. A clip whose RMS over the word union is under −70 dBFS fails as a logged row (a talker span under it fails too, once its spare reads are under it as well; owner, 2026-11-24 and 2026-12-01), since its speech labels would sit on digital silence. `swc/german/Aortendissektion@914740` has one 3.39 s word at −83.6 dBFS, with 84.1% of its stored samples exactly zero. About 1 row in 5,000 was measured like this.
15. SWC's local alignment is sometimes wrong. On the first real slice, 9 of 138 sampled samples (6.5%, indicative: a lag search can overfit), all in train, fit their labels much better 0.7 to 3 s away in raw audio. The test split comes from the same aligner, so it may be affected too; that is not measured. `swc/german/Drei_Chinesen_mit_dem_Kontrabass@34270` has words at 5.21 to 5.55 s on digital silence labelled speech, while 2.6 to 3.6 s at about -21 dBFS is labelled non-speech. The -70 dBFS row check averages the whole word union, so it cannot catch this. Labels also lead the audio by roughly 10 to 30 ms in raw SWC (a word-edge fit gives about 12 ms, 60 s windows about 30 ms; by median the onset is 40 ms early and the offset 17 ms late), stable and below G, and not caused by this pipeline. Question for the owner: does SWC need a per-article or per-chunk quality bar like the MFA one (see [Quality bar](#quality-bar))?
16. Clean padding is Gaussian dither at −90 to −70 dBFS, and MLS and SWC are cut at word gaps longer than G into chunks of at most 6.6 s speech, each padded to 10 to 20 s; the other cutting rules of [Sample cutting](#sample-cutting) stand with them.

## Left to the builder

- Module boundaries under `training/src/openvad_train/dataset/`.
- MFA batch size, job counts and temporary disk use.
- Noise suppression details, handset filter design and transient waveforms within the stated ranges. Chosen: the suppressor's noise floor is the 20th percentile of each frequency's power over the whole sample, which is non-causal and fine because the stored set is built offline, not streamed.
- Exact shard and Parquet row group sizes near the stated targets.

## Deferred

- Packet loss in the stored audio and each codec's own PLC.
- DTX and CNG with the labels they need (owner, 2026-12-22).
- EVS and music.
- Test-grid and Test-unseen-noise.
- A re-plan of CallHome: `plan` writes `gap_ms` 0 for turn-based sources (ADR 0022) and the published rows store 200. The labels are the same at both values, because the mask around each turn boundary covers every gap the rule would close, but the changed column changes the published files and with them the run ids of the benchmark dataset `openvad-medium`.
- The 500-clip hand check.
- CallHome forced alignment from TalkBank transcripts.
- Mixtures beyond one per clip.
- A construct worker killed by SIGKILL or SIGTERM leaves its `openvad-shard-*` staging directory in the temporary directory (`$TMPDIR`, else `/tmp`); `write_shard` removes it only on a normal exit or an exception, and nothing sweeps the leftovers.
- A lighter sizes pass of `plan`.
  A clip-level sizes pass, measured 2026-11-24, peaked at 16.7 GB RSS and took 1409 s on the full index (10.37 M clips); phobos has 18 GB.
  The per-sample pass (`sample_sizes`) that `plan` runs has no recorded measurement on the full index.
  A lighter version would stream per speaker and keep only integer columns (Polars columns instead of per-clip Python rows and `Clip` objects).
  Add it when `plan` must run on phobos (owner, 2026-11-24).
- Construct output across NumPy SIMD classes. NumPy picks its SIMD path at run time, and the fragments manifest records no CPU class. A build runs on one host, and both hosts (the workstation and phobos) are Zen 4 with AVX-512. Revisit before a build resumes on another CPU class.
