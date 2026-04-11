# Tasks are defined once in pyproject.toml ([tool.poe.tasks]) and run with
# poethepoet on every platform: `uv run poe <task>` (or `.venv/bin/poe <task>`).
# These targets are thin Unix convenience wrappers around the same tasks.
TARGETS := run list-backends test test-hardware test-presentation \
           test-performance test-middlebury test-all typecheck test-update \
           bench-metal-sad

.PHONY: $(TARGETS)
$(TARGETS):
	uv run poe $@
