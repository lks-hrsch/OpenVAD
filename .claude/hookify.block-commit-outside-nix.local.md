---
name: block-commit-outside-nix
enabled: true
action: block
event: bash
conditions:
  - field: command
    operator: regex_match
    pattern: (^|[;&|(\n]\s*)git\s+(-C\s+\S+\s+)?commit(?![-\w])
---

**`git commit` outside the Nix shell.** The pre-commit hooks run only there (`.claude/CLAUDE.md`, Working rules).
Run `nix develop -c git commit ...`. If signing fails, 1Password is locked: stop and ask the owner to unlock it.
If the words are only text in the command (a document, test data), write that file with the Write tool.
