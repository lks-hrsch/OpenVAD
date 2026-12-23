---
name: block-generated-edits
enabled: true
action: block
event: file
conditions:
  - field: file_path
    operator: regex_match
    pattern: (^|/)docs/(.*/)?generated/
---

**Edit under `docs/**/generated/`.** These files are written by `just docs-generated` (`docs/CLAUDE.md`).
Change `openvad_train.export_docs` and run `just docs-generated` instead.
