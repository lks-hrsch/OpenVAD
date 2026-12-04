---
name: warn-main-merge-push
enabled: true
action: warn
event: bash
pattern: \bgit\b(?=.*\bmain\b).*\b(merge|push)(?![-\w])
---

**Merge or push involving `main`.** Nothing goes into `main` without the owner's explicit go for this merge or push; an earlier go does not carry over.
If the owner has not said so in this conversation, stop and ask with a questionnaire.
