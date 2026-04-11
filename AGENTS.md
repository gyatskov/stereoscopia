# Python

Prefer uv for venvs and package management.
Use `uv pip` instead of `pip`if `uv` is installed on system.
Reuse current `.venv` when possible.

# SW Architecture

Code has strict layers:

```
 app
  |
  v
backends
```

this means, backends shall know nothing about the host internals and app calls backends through interfaces and does not need to know about their internals.

`src/stereoscopia/contracts.py` is the neutral shared module. The host compiles
configuration once into an immutable `PipelinePlan` and calls typed
`ComputeBackend` operations through the `BackendProvider` registry; it does not
branch on backend names. Backends must not import `app`, `session`, `config`,
`pipeline`, `camera`, or `presentation`. Native presenters under
`src/stereoscopia/backends/presentation/` may use shared presentation rendering
helpers and native display drivers, but not host orchestration modules.

# Checks

Tasks live in `pyproject.toml` (`[tool.poe.tasks]`); run them with poethepoet on
any platform via `uv run poe <task>`. The `Makefile` wraps the same tasks for
Unix (`make <task>`).

- `uv run poe test`: default correctness suite.
- `uv run poe test-all`: full suite including hardware, presentation, and performance markers.
- `uv run poe typecheck`: `mypy` using the project configuration.
