---
name: warn-pr-gate
enabled: true
action: warn
event: bash
pattern: (^|[;&|(\n]\s*)gh\s+pr\s+(create|ready|merge)\b
---

**Pull request.** Create or mark it ready only when `just check` has passed on exactly this commit; otherwise open it as a draft and say what is missing.
Merging is the owner's step: `gh pr merge` needs their explicit go for this pull request.
