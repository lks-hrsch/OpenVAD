---
name: block-bare-git-stash
enabled: true
action: block
event: bash
pattern: \bgit\s+stash(\s*($|[;&|)])|\s+(pop|save|-)|\s+(drop|apply)\s*($|[;&|)])|\s+push(?!.*\s-m\b))
---

**Untagged `git stash`.** All worktrees and sessions share one stash stack, so a bare stash, `pop` or an unnamed `drop` can take another lane's changes.
Set work aside with a temporary WIP commit, or `git diff > file` and `git apply`. If a stash is unavoidable: `git stash push -u -m "<unique-tag>"`, note its SHA from `git stash list --format='%H %gs'`, restore with `git stash apply <sha>`, then drop the entry found again by its tag.
