---
name: block-tests-init
enabled: true
action: block
event: file
conditions:
  - field: file_path
    operator: regex_match
    pattern: (^|/)tests/(.*/)?__init__\.py$
---

**`__init__.py` under a tests tree.** pytest would import it as the real package and shadow it (`.claude/CLAUDE.md`, Working rules).
Test files mirror the implementation tree without `__init__.py`; code in a package's `__init__.py` is tested by a `test_*.py` file, and shared helpers live in `training/tests/support/`.
