# Repository structure

Where each part of OpenVAD lives and where a new file goes.
The rules that bind work in each part are in the `CLAUDE.md` files ([root](../../../.claude/CLAUDE.md), [inferencing](../../../inferencing/CLAUDE.md), [benchmarking](../../../benchmarking/CLAUDE.md), [docs](../../CLAUDE.md)).

## Top level

| Path | Holds |
|---|---|
| `inferencing/` | the model and the engine: `openvad`, `openvad-core`, `openvad-rs`, `fixtures` |
| `training/` | the `openvad_train` package: dataset fetchers, the dataset construction pipeline, the smoke fixture export and the docs export |
| `tools/` | MFA and Kaldi as shallow submodules and `tools/mfa`, the uv project that builds them ([tools/README.md](../../../tools/README.md)) |
| `benchmarking/` | conventions only (`CLAUDE.md`); no adapters yet |
| `docs/` | the thesis, its shared sources and the project documents ([docs/README.md](../../README.md)) |
| `data/` | git-ignored data and weights; only [data/README.md](../../../data/README.md) is committed |
| `.claude/` | the project `CLAUDE.md`, settings and the hookify rules (`hookify.*.local.md`) |
| `justfile`, `pyproject.toml`, `Cargo.toml`, `rust-toolchain.toml`, `.cargo/config.toml`, `flake.nix`, `.envrc`, `.env.example` | build and environment |
| `uv.lock`, `Cargo.lock`, `flake.lock`, `skills-lock.json` | lockfiles |

## Workspaces

- Python: one uv workspace at the root with the members `training`, `inferencing/openvad` and `inferencing/openvad-rs`. `tools/mfa` is a separate uv project with its own `uv.lock`.
- Rust: one cargo workspace at the root with the members `inferencing/openvad-core` and `inferencing/openvad-rs`.
- Nix: the default shell (root `.envrc`), `.#docs` (`docs/.envrc`) for TeX Live and the tudcd-scr classes, and `.#align` for `just build-mfa`. Every step also works without Nix, with `rustup` and standalone uv.

## Inferencing

| Path | Holds |
|---|---|
| `inferencing/openvad` | the canonical PyTorch model (`src/openvad`); training imports it |
| `inferencing/openvad-core` | the Rust engine (`src/`), tests in `tests/` |
| `inferencing/openvad-rs` | the PyO3 bindings: Rust in `src/`, the Python package in `python/openvad_rs`, tests in `tests/` |
| `inferencing/fixtures` | the committed parity fixtures (`smoke/linear.safetensors`), written by `just fixtures` |

## Training

- `training/src/openvad_train/sources/<source>/`: one package per data source, its fetcher `fetch.py` (`just fetch <dataset>`) and, for the speech corpora, its adapter `adapter.py`; `sources/audio.py` and `sources/noise_frames.py` are shared by several sources.
- `training/src/openvad_train/`: `fetch.py` (the fetch command line) and `raw.py` (paths, downloads, manifests and locks shared by the fetchers and the pipeline).
- `training/src/openvad_train/dataset/`: the construction pipeline, one module per stage (`just dataset <stage>`); the stages are listed in [data/README.md](../../../data/README.md).
- `training/src/openvad_train/`: `export_smoke.py` (the parity fixture), `export_docs.py` (`just docs-generated`) and `design_resampler.py`.
- `training/tests/openvad_train/` mirrors `training/src/openvad_train/` file by file; helpers shared across test files live in `training/tests/support/`. No `__init__.py` under a tests tree.

## Docs

| Path | Holds |
|---|---|
| `docs/thesis/` | the thesis (`main.tex`, `chapters/`, `frontmatter/`, `appendix/`), built into `docs/thesis/build` |
| `docs/shared/` | bibliography, acronyms (the single source of truth) and macros |
| `docs/shared/generated/`, `docs/images/generated/` | numbers and figures written by `just docs-generated`; never edited by hand |
| `docs/tudcd-scr/` | the TU Dresden class bundle, a git submodule |
| `docs/project/adr/` | architecture decision records, one decision each ([README](../adr/README.md)) |
| `docs/project/spec/` | specs, `<topic>.md`: how a component is built and what it does; a spec headed `Historical:` is a superseded design, kept as the record |
| `docs/project/notes/` | notes and research findings, `<topic>.md`, with their sources: build and hardware, datasets, forced alignment, speech quality, MFA model coverage, ready-made alignments |

- A new spec goes to `docs/project/spec/`, a new decision to `docs/project/adr/`, a new note or research finding to `docs/project/notes/`.
- Implementation plans are working files: they stay uncommitted in `.superpowers/plan/` (git-ignored) and are not added to `docs/`.
