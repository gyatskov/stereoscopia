"""Host-side configuration file change detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .config import load_config

ConfigLoader = Callable[[str | Path], dict[str, Any]]
Signature = tuple[int, int, int] | None


class ConfigWatcher:
    """Poll a configuration file and load it after a successful change."""

    def __init__(self, path: str | Path, notify: Callable[[str], None],
                 loader: ConfigLoader = load_config):
        self.path = Path(path)
        self._notify = notify
        self._loader = loader
        self._signature = self._read_signature()

    def _read_signature(self) -> Signature:
        try:
            status = self.path.stat()
        except OSError:
            return None
        return status.st_mtime_ns, status.st_size, status.st_ino

    def poll(self) -> dict[str, Any] | None:
        signature = self._read_signature()
        if signature == self._signature:
            return None
        self._signature = signature
        try:
            cfg = self._loader(self.path)
            if not isinstance(cfg, dict):
                raise ValueError('configuration must be a JSON object')
            return cfg
        except (OSError, ValueError) as exc:
            self._notify(f'could not reload {self.path}: {exc}')
            return None
