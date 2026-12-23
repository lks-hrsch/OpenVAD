---
name: warn-plain-uv-sync
enabled: true
action: warn
event: bash
pattern: \buv\s+sync\b(?![^;&|\n]*(--all-packages|--project|--directory))
---

**`uv sync` without `--all-packages`.** In the repository root it removes the workspace packages and the `align` group, and the type check and tests then fail.
There, run `uv sync --all-packages --group align`.
