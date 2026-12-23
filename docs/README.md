# docs

The Master's thesis lives here, written in LuaLaTeX on the TU Dresden class bundle [tudcd-scr](https://github.com/tud-cd/tudcd-scr).

## Layout

- `thesis/`: the thesis, built with `latexmk` into `thesis/build/main.pdf`.
- `shared/`: bibliography, acronyms and macros.
- `shared/generated/` and `images/generated/`: numbers and figures written by `just docs-generated`.
- `project/`: the project documents in Markdown:
  - `adr/`: architecture decision records;
  - `spec/`: specs; those headed "Historical" are superseded designs;
  - `notes/`: notes and research findings: build and hardware, datasets, forced alignment, speech quality, MFA model coverage, ready-made alignments, the baseline results and the result of hypothesis 1.
  The [repository structure spec](project/spec/repo-structure.md) says where each part of the repo lives.
- `tudcd-scr/`: the class bundle, a git submodule pinned to `c436bf5`. The docs shell takes the same classes from the `tudcd-scr` input of `flake.nix`, which must name the same commit: when you move the submodule, change the rev in `flake.nix` and run `nix flake lock` too.

Never edit files under `generated/` by hand.
Change the script that writes them and run `just docs-generated` instead.

## Build with Nix

Run `cd docs && direnv allow` once to enter the docs shell, which brings TeX Live and the unpacked tudcd-scr classes.
Then, still inside `docs/`, run `just thesis`, or `just watch thesis` to rebuild on every save.

## Build without Nix (best effort)

The thesis only has to build in the Nix docs shell; machines without Nix, such as the TU Dresden HPC, need not build it.

Install a TeX Live newer than 2023.3 (tudcd-scr needs it) with LuaLaTeX, biber and latexmk.
Run `git submodule update --init docs/tudcd-scr` and then `cd docs/tudcd-scr && l3build install` to install the classes into your `TEXMFHOME`.
Then run `just thesis` from the repository root.
