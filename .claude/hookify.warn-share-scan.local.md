---
name: warn-share-scan
enabled: true
action: warn
event: bash
pattern: (^|[;&|(\n]\s*)(du|find|ls\s+-\w*R\w*)\s[^;&|\n]*(OPENVAD_DATA_DIR|/mnt/)
---

**Recursive scan of the network share.** The share is limited by its operations per second, so a scan slows every build and benchmark that reads it.
While one runs, read the manifest or index instead, or list one folder.
