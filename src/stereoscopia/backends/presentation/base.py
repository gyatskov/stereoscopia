"""Presentation protocols shared by host and native display adapters."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from ...contracts import (Buffer, DepthOptions, DisparityFrame, InputEvent,
                          MetricDepthFrame, StereoResult, ViewState)

EVENT_QUIT = 'quit'
EVENT_RESET = 'reset'
EVENT_ZOOM = 'zoom'
EVENT_ROTATE = 'rotate'
EVENT_CLOSE = 'close'


class PresentationDeviceMismatch(RuntimeError):
    """Raised when the compute device cannot back the native presentation."""


@runtime_checkable
class FrameRenderer(Protocol):
    """Render pipeline results into host arrays or native display buffers."""

    def render_image(self, buffer: Buffer, mode: str) -> Any:
        ...

    def render_disparity(self, disparity: DisparityFrame, mode: str,
                         color: Buffer | None = None) -> Any:
        ...

    def render_depth(self, depth: MetricDepthFrame,
                     options: DepthOptions,
                     color: Buffer | None = None) -> Any:
        ...

    def render_pointcloud(self, result: StereoResult,
                          state: ViewState) -> Any | None:
        ...

    def close(self) -> None:
        ...


@runtime_checkable
class Presenter(Protocol):
    """Own windows, normalize input events and present rendered frames."""

    supports_config_tree: bool

    def present(self, name: str, frame: Any,
                window_size: tuple[int, int], *,
                interactive: bool = False,
                mouse_callback: Any = None,
                key_callback: Any = None) -> None:
        ...

    def poll_events(self) -> list[InputEvent]:
        ...

    def set_window_title(self, name: str, title: str) -> None:
        ...

    def close(self) -> None:
        ...
