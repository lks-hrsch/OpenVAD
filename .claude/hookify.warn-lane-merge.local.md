---
name: warn-lane-merge
enabled: true
action: warn
event: bash
pattern: \bgit\b[^;&|\n]*\smerge\s[^;&|\n]*\btask/
---

**Merging a lane.** Its cleanup belongs to the same step: stop its teammate and reviewers, `git worktree remove` its clean worktree, `git branch -d` its branch.
