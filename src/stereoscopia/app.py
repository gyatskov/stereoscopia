from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from .session import StereoSession

BackendResolver = Callable[[dict[str, Any]], str]


class StereoApp(StereoSession):
    """Backward-compatible application entry point.

    The runtime behavior remains the same, but ownership of camera, backend,
    viewer and shutdown sequencing now lives in a dedicated session object.
    """

    def __init__(self, cfg: dict[str, Any], backend_name: str, *,
                 clock: Callable[[], float] = perf_counter,
                 config_path: str | Path | None = None):
        super().__init__(cfg, backend_name, clock=clock,
                         config_path=config_path)


def run(cfg: dict[str, Any], backend_name: str, *,
        config_path: str | Path | None = None,
        backend_resolver: BackendResolver | None = None) -> int:
    while True:
        app = StereoApp(cfg, backend_name, config_path=config_path)
        try:
            updated = app.run()
        finally:
            app.close()
        if updated is None:
            return 0
        cfg = updated
        if backend_resolver is not None:
            backend_name = backend_resolver(cfg)
