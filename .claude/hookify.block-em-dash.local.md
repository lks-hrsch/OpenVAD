---
name: block-em-dash
enabled: true
action: block
event: file
conditions:
  - field: content
    operator: regex_match
    pattern: \u2014
---

**Em dash in the new text.** The project never uses the em dash character (U+2014), in code, docs, comments or generated text (`.claude/CLAUDE.md`, Working rules).
Rewrite the sentence with a colon, a semicolon, parentheses or two sentences.
