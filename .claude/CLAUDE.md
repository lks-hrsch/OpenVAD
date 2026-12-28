# OpenVAD

A fully reproducible, real-time voice activity detector (VAD) for noisy telephone audio, built as a Master's thesis at TU Dresden: open architecture, open training code, public training data only, open evaluation.
The goal is to show how far a fully open VAD gets, not to beat Silero VAD.

## Project context

TU Dresden Master Informatik thesis, 22 weeks.
The preparation phase (core literature, design discussion, frontend and Mamba literature) is done.
Its results live in the ADRs (`docs/project/adr/`) and `docs/shared/acronyms.tex`; read them before design work.

## Research questions

- RQ1: training data.
- RQ2: model design and efficiency.
- RQ3: evaluation and generalisation.

## Pipeline

- Data and training are Python and PyTorch (`training/`).
- The canonical PyTorch model lives in `inferencing/openvad`. Training imports it; never duplicate model code in training.
- Inference is a hand-written forward pass in Rust (`inferencing/openvad-core`). The engine never uses ONNX Runtime, tract, burn or candle; `just guard-engine` enforces this ([ADR 0001](../docs/project/adr/0001-no-onnx-in-engine.md)).
- Weights move from PyTorch to Rust only as safetensors with documented tensor names, BatchNorm folded ([ADR 0002](../docs/project/adr/0002-safetensors-weights.md)).
- Python bindings use PyO3 and maturin (`inferencing/openvad-rs`).

## Parity

Parity is first-class. Parity tests must pass before any change to the model or the engine is done. See `inferencing/CLAUDE.md`.

## Evaluation

- Every system except the non-causal upper bounds runs causally through one common streaming interface. "Identical chunks" means the harness pushes the same fixed chunk into every adapter and each adapter buffers to its model's native call size. Outputs map onto the 10 ms grid by causal hold (the most recent probability already emitted, never a future one). Non-causal means needing the whole file; look-ahead is allowed and counts as algorithmic latency.
- Four test conditions ([ADR 0020](../docs/project/adr/0020-evaluation-benchmarks.md#conditions)), the last three derived from the same test set with the one OpenVAD resampler:
  - 16 kHz: the stored audio.
  - 8 kHz: decimate, interpolate; bandwidth is the only variable.
  - Telephone: decimate, G.711, interpolate; the codec changes as well.
  - Telephone with 5 % packet loss (proposed): the telephone condition with lost packets concealed after G.711.
- Exception to the one resampler: the row `alkove-8k` gets the 8 kHz signal and upsamples it with Alkove's own resampler ([ADR 0009](../docs/project/adr/0009-native-16khz-and-one-resampler.md)).
- pyannote, LibriVAD ViT and NeMo MarbleNet are labelled non-causal upper bounds.
- ONNX Runtime is allowed in `benchmarking/` only.
- See `benchmarking/CLAUDE.md`, the [benchmark prediction spec](../docs/project/spec/benchmark-predictions.md) and the [benchmark harness spec](../docs/project/spec/benchmark-harness.md).

## Licensing

- No GPL or unlicensed third-party code in the release.
- Never commit data or weights, except the small parity fixtures in `inferencing/fixtures`. Datasets and third-party weights are never redistributed; scripts fetch them.
- Every training dataset and anything rendered from it stays on the owner's network share; the workstation may read it and hold temporary copies. Training on TU Dresden Capella or the company cluster is blocked until the owner decides otherwise ([ADR 0024](../docs/project/adr/0024-training-data-licence-policy.md)).
- The TEN VAD adapter stays isolated (Agora non-compete, [ADR 0003](../docs/project/adr/0003-isolated-benchmark-adapters.md)).

## Environment

- Data paths come from `OPENVAD_DATA_DIR` (default `./data`). `OPENVAD_BENCH_CACHE` (default `/tmp/openvad-bench`) holds the benchmark harness's cached audio and `OPENVAD_TRAIN_CACHE` (default `/tmp/openvad-train`) the training cache: temporary local copies, never on the share.
- Machines:
  - NixOS x86_64 with CUDA, Ryzen 9 7900X + RTX 4090 (main dev),
  - macOS aarch64 M3 Pro,
  - TU Dresden HPC,
  - and a company cluster.
- The repo must work without Nix (uv, cargo). LaTeX is ok to just work on Nix. Nix and direnv are a convenience layer. Every build, training and benchmark step works with `rustup` (`rust-toolchain.toml`) and standalone uv; no build logic lives only in the flake.

## Build and hardware rules

Details and machine tables: `docs/project/notes/build-and-hardware.md`.

- PyTorch comes only as uv wheels pinned in `uv.lock`, never from nixpkgs.
- Release artefacts (wheels) target the generic baselines and select SIMD kernels at runtime.
- Never commit `target-cpu` (native or named). Local `target-cpu` experiments must be stated with any reported number.
- Kernel tiers: `scalar` (reference, defines the canonical result), `neon`, `avx2`, `avx512`, `avx512vnni`. Every tier has to compute INT8, the final precision ([ADR 0016](../docs/project/adr/0016-int8-ptq-optional-pruning-cut.md)).
- No BF16, FP16 or AMX kernels without asking the owner (BF16 only as a PyTorch study).
- `OPENVAD_KERNEL` forces a tier. An unsupported tier is an error, not a fallback. The selected tier is exposed and logged.
- Never hard-code "widest wins". `avx2` vs `avx512` on the company cluster is measured under full-node load.
- The plain code gets a second build with AVX2 and FMA, chosen at run time (whether it is a tier is open), and the compiler comes before kernels written by hand ([ADR 0026](../docs/project/adr/0026-engine-determinism-and-kernel-tiers.md); not built yet).
- Keep the single-stream API extensible to a batched multi-stream step.
- The size budget is bytes: if possible weights + state + activations fit 1 MB L2 per core.
- Determinism: engine output is bitwise identical across tiers and machines.
  - Canonical reduction order: fixed accumulators and summation tree in every tier.
  - Explicit `mul_add`/FMA in every tier; no fast-math or reassociation.
  - No platform libm for transcendentals.
  - No FTZ/DAZ changes without asking the owner.
- Required tests: every tier vs `scalar` bitwise, golden checksums, and PyTorch parity per layer against the exported model within the limits of ADR 0002 (`1e-6 * max(1, |value|)`; for log-mel in parts), offline and streaming.
- Timing and RTF are measured on CPU only, never GPU. On the TU Dresden HPC, CPU timing runs on Barnard (Sapphire Rapids CPU nodes), not Capella (GPU nodes); headline RTF comes from the reference CPU (the workstation, see the notes).
- Every benchmark report records machine, CPU, flags, tier, versions, commit, governor/boost, threads and pinning (fields in the notes).
- The engine runs one stream on one thread; benchmarks pin one thread per stream on Linux.
- The engine runs natively at 16 kHz, upsamples 8 kHz internally with the one finite impulse response resampler, rejects other rates, takes the rate at stream creation and accepts any block length. Training uses that resampler via `openvad-rs`; the 8 and 16 kHz conversions of benchmark audio are prepared offline with it (except for the row `alkove-8k`; other rates use ffmpeg, [ADR 0009](../docs/project/adr/0009-native-16khz-and-one-resampler.md)), and adapters never depend on `openvad-rs`. `inferencing/openvad-core` implements the 2:1 resampler, `linear` and the safetensors loader `load_f32`, with a single `mul_add` accumulator chain per output, scalar except that the resampler computes several outputs side by side on x86-64 with AVX2 and FMA (detected at run time, same bits); the streaming API, rate checks, multi-accumulator pairwise summation tree, further kernel tiers, `OPENVAD_KERNEL` and golden checksums beyond the resampler's known vector are design rules, not yet implemented ([ADR 0026](../docs/project/adr/0026-engine-determinism-and-kernel-tiers.md)).
- Speed baselines: Silero VAD 6.3 on ONNX Runtime with `intra_op_num_threads = 1`; PyTorch with `torch.set_num_threads(1)`.

## Working rules

- KISS and YAGNI: build nothing without a present user; defer it and list it.
- Conventional Commits.
- Commit inside `nix develop` (`nix develop -c git commit ...`): the pre-commit hooks come from `git-hooks.nix` in `flake.nix` and run only there. Never bypass them with `PRE_COMMIT_ALLOW_NO_CONFIG`.
- Never use the em dash character.
- Before a commit, run the test files of every module that imports what you changed, in `training/tests` and in `benchmarking/bench/tests`: the benchmark front imports `openvad_train`, so a changed constant there breaks tests here.
- A test that needs a random event (a lost packet, a long burst) uses an input on which the event is practically certain, not a seed on which it happens to occur.
- One heavy job at a time on a machine: a full check, a training, a cache build or a benchmark. A timing needs the machine to itself.
- After a squash merge, a branch stacked on the merged one conflicts with `main`. If the squash commit's tree equals the merged branch's last commit (`git diff` is empty), run `git merge -s ours <squash commit>` on the stacked branch, then merge `main`.
- The hookify rules (`.claude/hookify.*.local.md`) are tracked: hookify reads them from the current worktree only.
- Tests mirror the implementation tree and keep its file names: `training/src/openvad_train/sources/callhome/fetch.py` is tested by `training/tests/openvad_train/sources/callhome/fetch.py`, and a crate's `src/lib.rs` by its `tests/lib.rs` (or `tests/lib.py` for the PyO3 bindings). Helpers shared across test files live in `training/tests/support/` (tests of a support helper itself keep a `test_*.py` prefix so they do not collide with the helper's name). Never add an `__init__.py` under a tests tree: pytest would import it as the real package and shadow it, so code in a package's `__init__.py` keeps a `test_*.py` file.

## Language

- Everything written to the repo is English: code, identifiers, comments, docstrings, commit messages, issues, README, docs, notes, LaTeX thesis, paper, slides and generated text. This holds even when the owner writes in German.
- Reply in chat in english always.
- Use British spelling (normalisation, quantisation), matching the existing docs.

## Design records

- Design decisions are ADRs, one decision per record. Before writing or changing one, read `docs/project/adr/README.md` for the status values and the rule that only the owner changes a status.
- A number that an ADR decision rests on comes from code committed in the same pull request; the record names that code (owner, 2026-12-23). Mark every other measured number as a one-off measurement and say how it was made.
- New specs go to `docs/project/spec/`, never `docs/superpowers/`. Implementation plans stay uncommitted in `.superpowers/plan/`.
- `docs/shared/acronyms.tex` is the single source of truth for acronyms. Every new acronym gets `short`, `long` and `definition` there.

## Repo map

- `inferencing/openvad`: canonical PyTorch model.
- `inferencing/openvad-core`: Rust inference engine.
- `inferencing/openvad-rs`: PyO3 bindings.
- `inferencing/fixtures`: parity fixtures.
- `training/`: the `openvad_train` package: `sources/<name>/` (each data source's fetcher and, for the speech corpora, its adapter), `raw.py` (shared download, manifest and lock helpers), the `dataset/` construction pipeline (`just dataset`), the `train/` package (`just train`), the smoke fixture and docs exports.
- `tools/`: MFA and Kaldi as shallow submodules, `tools/mfa` (the uv project that builds them), `tools/README.md`.
- `benchmarking/`: the benchmark harness: `bench/` (the front, package `openvad_bench`: preparation, scheduling, scoring), `driver/` (the shared driver, package `openvad_bench_driver`), `adapters/<adapter>/` (one uv project per adapter; an adapter may serve several rows) and `CLAUDE.md`.
- `docs/`: thesis and shared LaTeX sources; see `docs/README.md`.
- `docs/project/`: ADRs (`adr/`), specs, some of them historical designs (`spec/`), and notes and research findings (`notes/`); the full layout is in the [repository structure spec](../docs/project/spec/repo-structure.md).
- `data/`: git-ignored data and weights, only `data/README.md` is committed.
- `justfile`, `flake.nix`, `Cargo.toml`, `pyproject.toml`, `rust-toolchain.toml`: build and environment.

## `just` recipes

- `just setup`: fetch the `docs/tudcd-scr` submodule and install the Python workspace (never clones `tools/`).
- `just fmt`: format all code.
- `just check`: lint and type-check everything (except that the notebooks are not type-checked and the speed tool of notebook 09, behind the feature `speed-tool`, is neither compiled nor linted), plus the lockfile check, the large-file guard, the notebook output guard (no committed `.ipynb` keeps outputs, ADR 0024), fixtures, the engine guard and tests. It sets `OPENVAD_REQUIRE_FFMPEG=1`, so the codec tests fail, not skip, without the pinned ffmpeg (`data/README.md`).
- `just test`: run all tests.
- `just test-py [args]`: run the Python tests; the arguments go to pytest (`--cov` measures the line coverage). `.github/workflows/tests.yml` runs it on every pull request.
- `just fetch <dataset>`: fetch one public dataset into `$OPENVAD_DATA_DIR/datasets/raw` (see `data/README.md`).
- `just bench [flags]`: run the reference VADs on the benchmark datasets, score them and print the table; `--speed` times the causal systems instead ([benchmark harness spec](../docs/project/spec/benchmark-harness.md)).
- `just bench-prepare <dataset>`: write a benchmark dataset's manifest and labels to the share and fill the local audio cache (`librivad-medium`, `openvad-medium`, `librivad-small`, the condition datasets `<base>-8k`, `<base>-tel` and `<base>-tel5` of the first two, their 8 kHz audio `<base>-8k-native` and `<base>-tel-native`, and `librivad-small-8k-native`, all rendered from their prepared base, `simsamu-8k-native`, cut from the prepared `simsamu`, and `ava`, `simsamu` and `picovoice`, built from their fetched trees).
- `just bench-fetch <system>`: download the pinned weights of one row into `$OPENVAD_DATA_DIR/models/<adapter>/`.
- `just bench-verify <system>`: run the causality tests on real audio with the real weights.
- `just bench-meta [flags]`: add `upstream`, `pin`, `runtime_versions` and `upsampling` to the `meta.json` of every current run that lacks them; refuses next to a bench command or a leftover driver.
- `just check-adapters`: lock-check, lint and test every benchmark adapter in its own environment, with the weights required (except for an adapter with no pin yet); not part of `just check`.
- `just fixtures`: regenerate the parity fixture (`just check` fails if the committed one is stale).
- `just lint-py`: lint, format-check and type-check Python.
- `just test-rs`: run Rust tests.
- `just lint-rs`: check Rust formatting and clippy.
- `just guard-engine`: fail if any Rust crate pulls in a third-party inference runtime.
- `just notebooks [names]`: execute the concept notebooks in `training/notebooks` (named without `.ipynb`; none means all) into `$OPENVAD_DATA_DIR/notebooks` as HTML; the notebooks themselves stay without outputs.
- `just thesis`: build the thesis PDF into `docs/thesis/build`.
- `just watch <doc>`: rebuild a document on every save.
- `just docs-generated`: regenerate numbers and figures under `docs/`.
- `just dataset <stage>`: run one dataset construction stage (`python -m openvad_train.dataset`); every stage is listed in `data/README.md`.
- `just train-cache [split ...] [--tier medium]`: copy the published train and validation samples of a tier (default Small) to the local training cache (`data/README.md`).
- `just train --name <run>`: train the model on the local cache into `$OPENVAD_DATA_DIR/runs/<run>/`. `--representation` (`stft`, `log_stft`, `log_mel`, `pcen`; default `log_mel`) and `--backbone` (`conv`, `gru`, `lstm`; default `gru`) pick the model variant. It refuses uncommitted code without `--allow-dirty`. SIGTERM or Ctrl+C stops it with a checkpoint; the same command plus `--resume` continues it.
- `just build-mfa`: fetch the `tools/` submodules, compile Kaldi into `tools/kaldi/dist` and sync `tools/mfa`; needs `initdb` and `pg_ctl` (see `tools/README.md`).
- `just mfa <args>`: run `mfa` from `tools/mfa` with the Kaldi binaries on `PATH`.
- `just check-files`: the part of `just check` for lockfiles, file sizes, notebook outputs and the parity fixture.
- `just skills`: restore the Claude skills pinned in `skills-lock.json` (needs Node).
