# CLAUDE.md: rules for AI contributors

This is a small learning project that screens and ranks US stocks. It never trades.

## Open tasks
- `TO_DO.md` lists them, with when to work on them unasked and what always needs Jacob. Scratch tasks out there when they are done.

## Interfaces
- `docs/CONTRACT.md` defines schemas and signatures. Change it in the same commit as any interface change.

## Code quality
There is no line limit. Length is fine when the code is modular, readable and efficient. Bloat and shortcuts are not.
- Give each module and function one clear job. Split them when they take on a second one.
- Write plainly: descriptive names, explicit calls, no tricks to save lines.
- Reuse shared code through a public function. Do not copy it, and do not import another module's private helpers.
- Add an abstraction, module or script only when current code needs it, not in case something might.
- Remove dead code, duplicate logic and one-off scripts.
- Fix causes. Do not patch symptoms to get something running.
- Never add order placement or broker integration.

## Data and leakage
- Anything at date t uses only data known at the close of t.
- Never back-fill. Never use negative shifts outside `make_labels`. Never fit on test dates.

## Evaluation integrity
- Never loosen the `has_edge` gate, change seeds, or weaken a test to get a pass.
- "No edge" is a valid result. Report it as such.
- Sentiment is display-only until enough snapshots exist.
- Synthetic output must say `SYNTHETIC DATA`.

## Unattended work
- An agent working without supervision, such as one started by Claude Duet, must follow `docs/NIGHT_RULES.md`.
- It may merge features into `dev`. It never merges into `main` and never publishes a release.

## Commands
- Install: `uv venv && uv pip install -e ".[dev]"`
- Test: `.venv/bin/pytest`
- Lint: `.venv/bin/ruff check . && .venv/bin/ruff format --check .`
- Run: `.venv/bin/stockrec evaluate --synthetic noise`
