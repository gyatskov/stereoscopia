from __future__ import annotations

from typing import Any


class CocoaApplicationOwnership:
    """Create the process-wide NSApplication once and count active displays."""

    def __init__(self) -> None:
        self._app: Any | None = None
        self._users = 0

    @property
    def users(self) -> int:
        return self._users

    def acquire(self, cocoa: Any) -> Any:
        if self._app is None:
            app = cocoa.NSApplication.sharedApplication()
            app.setActivationPolicy_(
                cocoa.NSApplicationActivationPolicyRegular)
            app.finishLaunching()
            self._app = app
        self._users += 1
        return self._app

    def release(self) -> None:
        if self._users:
            self._users -= 1
