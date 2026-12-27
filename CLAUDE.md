# Sphere Diffraction

Python library for Mie-theory electromagnetic scattering simulation and inverse design of multilayer spheres.

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for a full description of the project structure, modules, and data flow.

Keep `docs/` in sync: whenever you change project architecture (modules, public signatures, data flow, test layout), update the relevant docs in the same change — don't wait to be asked.

## Working process

Discuss and reach explicit agreement on scope before implementing. A question
("are these good sources?", "should I do X?") is a discussion, not approval to
build — answer it and wait. When a task has multiple parts, propose the
breakdown and get a go on each. Build only what was agreed: do not add adjacent
things (extra tests, exports, README sections, helper modules) unprompted —
surface them as suggestions instead.

When reporting to the user, be concise.

## Code style

Follow [code-conventions.md](code-conventions.md), including its read-back check
before reporting any code or tests.

No rationale in code or public docs: keep the why and any chat context out of
comments, docstrings and `docs/`. It belongs in commit messages.

## Do not scan

- `.venv/` — Python virtualenv, not project source
- `__pycache__/`, `*.pyc`, `.pytest_cache/`

## Run tests

```
pytest
```
