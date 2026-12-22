---
name: warn-hashed-benchmark-files
enabled: true
action: warn
event: file
conditions:
  - field: file_path
    operator: regex_match
    pattern: (src/openvad_train/dataset/(narrowband|g711)\.py|src/openvad_bench/render\.py|benchmarking/driver/src/.*|benchmarking/adapters/[^/]+/(src/.*|system\.toml|uv\.lock))$
---

**This file's bytes are part of benchmark hashes.** Any edit, a comment included, makes finished runs or rendered datasets stale, and they must run again.
Edit it only if the task is about this file, and name the runs that become stale in the commit and to the owner.
