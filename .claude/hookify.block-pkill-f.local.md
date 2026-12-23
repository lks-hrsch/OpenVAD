---
name: block-pkill-f
enabled: true
action: block
event: bash
pattern: (^|[;&|(\n]\s*)pkill\s+(-\S+\s+)*-\w*f
---

**`pkill -f`.** The pattern also matches the shell that runs it and the runs of other lanes.
Stop a program by the process id noted at its start, or a background task by its task id.
If the words are only text in the command (a document, test data), write that file with the Write tool.
