# Changelog

## 0.1.3 - 2026-11-27

Behaviour change: `trajtest run` output and one error path.

- `trajtest run` no longer ends with a `PytestAssertRewriteWarning: Module already imported so cannot be rewritten; trajtest` warning block. The README's sample output now matches a real run.
- `load_trace` on a line that is valid JSON but not an object (`[1, 2]`) raised AttributeError; it now raises `ValueError: path:LINE: expected a JSON object per line`.

## 0.1.2 - 2026-11-27

- `trajtest run` now passes `--rootdir` from the test file, so pytest no longer crashes while scanning parent directories.

## 0.1.1 - 2026-11-08

First release on PyPI.

- pytest plugin and `trajtest` CLI for asserting on what an agent did (its tool calls and requests), not only its final text.
- `Expect` matchers, including `no_repeated_calls` loop detection.
- Load and save redbg traces (`load_trace`, `Trajectory.save_trace`).
