"""Host-owned camera view state and presentation window policy."""

from __future__ import annotations

from typing import Any, Iterable

from .backends.presentation.base import (EVENT_CLOSE, EVENT_QUIT,
                                         EVENT_RESET, EVENT_ROTATE,
                                         EVENT_ZOOM)
from .contracts import InputEvent, ViewState


class ViewController:
    def __init__(self, viewer_cfg: dict[str, Any]):
        self.viewer_cfg = viewer_cfg
        self.initial_distance = float(viewer_cfg['camera_distance'])
        self.min_distance = float(viewer_cfg['min_distance'])
        self.rotate_speed = float(viewer_cfg['rotate_speed'])
        self.zoom_step = float(viewer_cfg['zoom_step'])
        self.state = ViewState(distance=self.initial_distance)
        self.primary_window: str | None = None
        self.enabled: set[str] = set()
        self.quit_requested = False

    def enable(self, name: str) -> None:
        self.enabled.add(name)

    def is_enabled(self, name: str) -> bool:
        return name in self.enabled

    def handle(self, events: Iterable[InputEvent]) -> bool:
        for event in events:
            if event.kind == EVENT_QUIT:
                self.quit_requested = True
            elif event.kind == EVENT_RESET:
                self.state = ViewState(distance=self.initial_distance)
            elif event.kind == EVENT_ZOOM:
                factor = max(0.01, 1.0 - event.value * self.zoom_step)
                self.state.distance = max(
                    self.min_distance, self.state.distance * factor)
            elif event.kind == EVENT_ROTATE:
                if event.name == 'yaw':
                    self.state.yaw += event.value * self.rotate_speed
                elif event.name == 'pitch':
                    self.state.pitch = max(
                        -1.5, min(
                            1.5,
                            self.state.pitch + event.value *
                            self.rotate_speed))
            elif event.kind == EVENT_CLOSE:
                self.enabled.discard(event.name)
                if event.name == self.primary_window:
                    self.quit_requested = True
        return self.quit_requested
