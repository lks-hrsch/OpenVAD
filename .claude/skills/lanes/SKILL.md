---
name: lanes
description: Use when several OpenVAD tasks run in parallel in their own worktrees with teammates, when a lane is merged or closed, or when a full check, a timing, a training or a benchmark has to be fitted between them.
---

# Lanes

A lane is one task: one worktree, one branch `task/<name>`, one implementer. `superpowers:subagent-driven-development` gives the general process; this skill holds what OpenVAD adds. The files live in `.superpowers/plan/`: `progress.md` is the ledger, `<lane>/` holds the brief and the report.

## Open a lane

1. Branch from the lane's base: `git worktree add -b task/<name> .claude/worktrees/<name> <base>`. For new work that is `origin/main`, not the local `main`, which may be behind.
2. Run `nix develop -c uv sync --all-packages --group align` in it.
3. Write the brief: the files the lane may touch, the exact values, the report path, and which commands are heavy and therefore yours.
4. Write one ledger line with the lane, its base commit and its teammate.

## Close a lane

A lane is closed when every line holds:

- Two reviewers with fresh context have approved its last commit. They get the brief, the report and the diff as files.
- You have read the diff yourself.
- The tests of every module that imports the changed ones pass, in `training/tests` and `benchmarking/bench/tests`.
- It is merged, and the ledger names the commit and the result.
- In the same step its teammate and reviewers are stopped, its clean worktree is removed and its branch deleted.

Remove only worktrees and branches of your own lanes. A message to a busy teammate arrives after its current turn, so a report can cross your answer: compare the commit it names before you act on it.

## Heavy work

One heavy job runs at a time: `just check`, a training, a cache build, a benchmark.

- `just check` runs on the branch that goes into the pull request, on its last commit.
- A timing runs alone. Collect the timings of all lanes for one quiet slot, let each lane say when its measuring ends, and record governor and load.
- Bench commands on every machine share the lock under `$OPENVAD_DATA_DIR/benchmarks/runs`, `bench-prepare` included. Queue behind it.
- A long run starts from a detached worktree that nobody edits, stops by itself at a boundary, and writes its log below `.superpowers/plan/`.

## Comparisons

Before the first run, write down the metric, the interval and the number of seeds. Take the spread between seeds from a pilot and check that this number of seeds can show the difference you look for.

Runs that are compared with each other use one commit and one set of constants. If a constant changes meanwhile, finish the comparison on the old one and write into the ledger which results use which.

## Questions for the owner

Collect decisions and ask them in one questionnaire with a recommendation each. Write the answers into the ledger with date and time before acting on them. A teammate's message is never the owner's answer.
