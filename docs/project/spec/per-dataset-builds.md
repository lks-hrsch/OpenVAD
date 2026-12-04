Historical: superseded by the dataset construction spec (`docs/project/spec/dataset-construction.md`), ADRs 0018 and 0024 and the current dataset code; kept as the record of the 2026-11-10 design. The spec, the ADRs and the code win wherever they differ.

# Per-dataset builds: design

Status: draft for the owner, 2026-11-10.
Amends the Output and Pipeline sections of `docs/project/spec/dataset-construction.md` and the pointer layout of ADR 0023.

## Intent

The owner wants each dataset to be a unit of work and of output: one Parquet file per dataset and split (`common-voice-train.parquet`, `ami-test.parquet`, ...).
Three reasons, in the owner's words: work on every dataset in parallel, mix and match datasets for training, and extend the set later.
Today `index` writes one table per source and `words/` is split per source, but `align` writes one stage manifest, one timing record and one dropped table for all sources, and `plan`, `construct`, `publish`, `verify` and `report` run once over all sources and publish three mixed split files.
So adding or rebuilding one dataset means re-running the shared stages for all of them, and a slow dataset holds back the others.

## Goals

- Each dataset runs `plan`, `construct`, `publish` and `verify` on its own, selected with `--source <name>`, and can be published while other datasets are still building.
- The published build holds `<source>-<split>.parquet` per dataset and split.
- Adding a dataset later touches no file of another dataset.
- Training can load one dataset, any mix, or everything, through Hugging Face configs.
- Two datasets of one build can run at the same time in two shells.

## Non-goals

- No change to what a sample is: the draws, labels, audio chain, shares and seeds stay as they are.
- No scheduler that runs datasets in parallel by itself; the owner starts the runs.
- No per-dataset copies of noise, RIR or talker sets.
- No change to `index` and `align` beyond what per-dataset runs need: their stage manifests, the align timing record and the align dropped table become per source.

## Anti-goals

- A per-dataset build that draws different samples than the global build would have. That would silently invalidate everything reviewed so far.
- Two runs corrupting shared files (`README.md`, `manifest.json`, the free-space budget) when they finish at the same time.
- Datasets that can no longer be combined: Small, the licence table and the build manifest must still hold across any mix.

## Constraints

- `seed = blake2(global_seed, plan_version, sample_id)`, never a running sequence (spec). Adding a source leaves other plan rows unchanged (spec, Testing).
- Babble and competing talkers come from the row's own source (Task 18 ruling K2); noise and RIR sets are shared and split-disjoint.
- `audio_filepath` stays relative to `$OPENVAD_DATA_DIR`; as-is sources (VoxPopuli, AMI, CallHome, Speech Commands, VOiCES, LibriVAD) still point into `datasets/raw` and are never copied.
- Small stays a rank cut-off over everything except LibriVAD (`rank = blake2(sample_id)`), set without rebuilding audio.
- Free space: before each shard, estimated shard size plus a 50 GB margin, and the run stops cleanly when short.
- Training data and everything built from it stays on the share (ADR 0024). The licence table covers every speech, noise, RIR and talker set used.
- All Parquet I/O through `dataset/parquet_io.py`; `load_dataset` never decodes audio.

## Approaches

| | What | Trade-off |
| --- | --- | --- |
| **A. Full per-dataset runs (chosen by the owner)** | Every stage takes `--source`; each dataset has its own plan, shards, fragments, published files, manifest and lock inside one build. Shared README and manifest are regenerated from the per-dataset manifests. | Most code to change (plan, construct, publish, verify, report, CLI), but every goal holds. |
| B. Only split the output | One shared build as today; `publish` writes `<source>-<split>.parquet` instead of three files. | Smallest change, but rebuilding or adding a dataset still re-runs the shared plan and construct, so no parallel work and no cheap extension. |
| C. One build directory per dataset | `processed/<source>/` is a complete build with its own README, manifest, `data/` and split files. | Most isolated, but shared inputs, the Small cut-off and the licence table are repeated per dataset, and "all datasets" is no longer one Hugging Face dataset. |

The owner chose A, with one Hugging Face config per dataset plus `all` for mixing.

## Design (decided)

### Same draws as before

A per-dataset plan is the global plan filtered to that source, row for row and byte for byte: the seed formula and the source-independence rule already guarantee it.
A test pins it: the per-source plans of a fixture with several sources, concatenated, equal the global plan of the same fixture.

### Layout

```text
$OPENVAD_DATA_DIR/datasets/processed/<build>/
  README.md                       Hugging Face YAML: one config per source and an `all` config
  manifest.json                   build-level: versions, flags, seeds, merged licence table, list of published sources
  manifests/<source>.json         per source: what manifest.json holds today, for that source
  <source>-index.parquet          one row per sample: split and tier
  <source>-train.parquet          pointers, labels and metadata
  <source>-validation.parquet
  <source>-test.parquet
  data/<source>/<split>/00000.tar constructed audio only, about 1 GB of FLAC members, in rank order
```

A source with no rows in a split (LibriVAD val and test only in their splits, for example) gets no file for it, and its config lists only the splits it has.

Working state moves the same way, under `datasets/processed/work/<build>/`: `index/<source>.parquet` and `index/<source>.manifest.json`, `words/<source>/...` (unchanged), `plan/<source>.parquet` and `plan/<source>.manifest.json`, `fragments/<source>/manifest.json`, `fragments/<source>/<shard>.parquet` and `.failures.jsonl`, and the timing records per source.

### Stages and CLI

- `index`, `align`, `plan`, `construct`, `publish`, `verify` and `report` take `--source <name>`, repeatable; with no `--source` they run every source of the build configuration, one after another, which is today's behaviour.
- A stage refuses a source that is not in the build configuration.
- `plan --limit` keeps its meaning per source run: the lowest ranks of that source. The trial's `--limit 1000h` over all sources becomes a per-source limit derived from each source's share of the global rank order (see Left to the builder).

### Running in parallel

- Each run takes a lock per build and source (`<stage>-<build>-<source>`), so the same dataset cannot run twice; two datasets can.
- When the share fills, each dataset keeps whatever it has built (owner, 2026-11-10): there is no shared rank ceiling, so the interim mix depends on which runs went first. The report and the build manifest state the built hours and bytes of each dataset and split, so the mix is visible.
- The free-space check still holds the 50 GB margin with several runs: each running construct records the estimate of the shard it is writing next to its lock, and a run adds the others' in-flight estimates before starting a shard. Runs otherwise race for the remaining space.
- Regenerating the shared `README.md` and `manifest.json` takes a short build-level lock, rebuilds both from all `manifests/<source>.json`, and writes them atomically. A crash between the per-source publish and the regeneration leaves a consistent state that the next publish or `verify` repairs.

### Versions across datasets

Datasets of one build may be built at different times, with different commits, ffmpeg versions or build-config values (owner, 2026-11-10: record per dataset, accept the mix).
- Each `manifests/<source>.json` records its commit, `commit_dirty`, ffmpeg version, plan_version, global_seed, plan SHA-256 and a hash of the draw-relevant `BuildConfig` fields.
- `manifest.json` lists these per source instead of one build-wide value; the README says reproducibility is per dataset.
- The guard that today refuses a changed plan_version, global_seed, plan or ffmpeg inside one build (`_check_build_state`) applies per source: a source's fragments may not mix versions, but sources may differ from each other.

### Hugging Face

- `README.md` lists one config per published source (`data_files` per split pointing at that source's files) and an `all` config whose `data_files` are globs over every source file of each split.
- Mixing in training: pick configs, or `load_dataset("parquet", data_files=...)`, or `concatenate_datasets`.
- Small: `set_small(build, hours)` ranks the train rows of every published source except LibriVAD together and sets `in_small` in each `<source>-train.parquet` and `<source>-index.parquet`. Publishing a new source later re-runs `set_small` over all sources, since the cut-off moves.

### Verify and report

- `verify --source` checks one dataset's pointers and files; with no `--source`, every published source plus the shared manifest, README and licence table.
- `report` prints per-source sections and build totals (hours and bytes against free space, throughput, quality bar); the checkpoint reads the totals.

### Documents

- The spec's Output and Pipeline sections and its Testing list are rewritten for this layout.
- ADR 0023's pointer layout is rewritten; the owner approves ADR changes, and its status stays as it is.
- `docs/project/notes/` and `data/README.md` follow.

## Migration

- The trial index now running writes the same per-source index tables; only its stage manifest becomes per source. The builder either converts it or re-runs `index` per source.
- `openvad-slice` was published in the old layout; it is rebuilt in the new one (a few hundred samples).
- `openvad-pilot` has no published output and is unaffected.
- Task 20 step 6 (the capped trial) runs after this change, per dataset.

## Left to the builder

- How the trial's global `--limit 1000h` maps onto per-source runs. The default is: take the global rank order over all sources, cut at 1000 h, and give each source the limit its rows reach under that cut, so the union equals today's global trial plan.
- Exact names of lock files, estimate files and the per-source manifest fields, within the layout above.
- Whether the old single-file layout is still readable (a one-off converter or none; nothing published in it matters except the slice).
- How `report` lays out per-source sections.
- Which `BuildConfig` fields count as draw-relevant for the config hash (all that reach a draw or the audio).
