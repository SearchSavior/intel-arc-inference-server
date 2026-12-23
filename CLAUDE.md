# Working in this repo

An inference engine for Intel Arc Pro B70, B65 and B60 cards (Level Zero, OpenCL C kernels compiled ahead of time with
ocloc). [docs/04-architecture.md](docs/04-architecture.md) describes how it is built,
[docs/18-development.md](docs/18-development.md) how to run, profile and test it. A `CLAUDE.local.md` beside this file
holds a machine's own rules; read it too when it is there.

## Code

- Every changed line traces to the task. Match the surrounding code's style, naming and comment density.
- Mention unrelated dead code; don't remove it.
- No single-use abstractions, and no error handling for cases that cannot happen.
- Comments, messages and docs state what the code does and why, as it is now. They name no tickets, plans or history.

## Tests

- Tests that need model files or reference data skip (exit 77) when those are not present; `B70_DATA` names the
  reference data root (docs/environment-variables.md).
- Check a change with the test or run that would fail without it.
- A change to a model's planner, scratch sizes or prompt walk covers every pass and mode it reaches
  (`--prefill-backend l0` / `l0-int8`, `--kv-cache bf16` / `int8`, one card / `tp`), and the host-only plan test covers
  each combination at the default and the largest context.

## Contracts

- A verify row's bits do not depend on which list computes it (the plain step, 2..4, 5..8 or 16 rows, several
  requests' row lists): a kernel role has one form at every row count. docs/19-reproducibility.md lists the cases that
  hold only with `--deterministic`.
- One card and `tp` stay in step: a prompt-pass or decode feature is built for both.
- The default prompt pass is lossless; an approximation belongs to `--prefill-backend l0-int8`.

## Docs

- README.md holds current numbers and how to run; the detail behind them is in docs/benchmarks.md. A number cell is one
  plain figure with its size label, e.g. "(32k, int8)".
- A page opens with what it covers and explains a term where it first appears.
- A paragraph, bullet or table cell that ends in a command, flag or path carries no full stop after it.
