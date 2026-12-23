---
name: block-em-dash-bash
enabled: true
action: block
event: bash
pattern: \u2014
---

**Em dash in the command.** The project never uses the em dash character (U+2014), commit messages and heredoc-written files included (`.claude/CLAUDE.md`, Working rules).
Rewrite the text with a colon, a semicolon, parentheses or two sentences; to search for it, write `\u2014` instead of the character.
