"""Metal native rendering and presentation adapters."""

from __future__ import annotations

import importlib
import sys
from typing import Any

from ...contracts import (Buffer, DepthOptions, DisparityFrame, InputEvent,
                          MetricDepthFrame, StereoResult, ViewState)


class MetalPointCloudViewer:
    def __init__(self, cfg: dict[str, Any],
                 state: ViewState | None = None):
        self.cfg = cfg
        self.state = state or ViewState(
            distance=float(cfg['camera_distance']))
        self.roi_bounds: list[tuple[Any, Any]] = []
        self.source: Any = None

    @property
    def yaw(self) -> float:
        return self.state.yaw

    @property
    def pitch(self) -> float:
        return self.state.pitch

    @property
    def distance(self) -> float:
        return self.state.distance


class MetalFrameRenderer:
    """Render Metal buffers natively without processed readback."""

    def __init__(self, backend: Any, viewer_cfg: dict[str, Any]):
        self.backend = backend
        self.viewer: MetalPointCloudViewer | None = MetalPointCloudViewer(
            viewer_cfg)

    def render_image(self, buffer: Buffer, mode: str) -> Buffer:
        return self.backend.render_image(buffer, mode)

    def render_disparity(self, disparity: DisparityFrame, mode: str,
                         color: Buffer | None = None) -> Buffer:
        return self.backend.render_disparity(
            disparity, mode, color=color)

    def render_depth(self, depth: MetricDepthFrame,
                     options: DepthOptions,
                     color: Buffer | None = None) -> Buffer:
        return self.backend.render_depth(
            depth, options.max_depth, options.display, color=color)

    def render_pointcloud(self, result: StereoResult,
                          state: ViewState) -> Buffer | None:
        if self.viewer is None or result.points is None:
            return None
        self.viewer.state = state
        self.viewer.source = self.backend._image(result.color)
        return self.backend.render_pointcloud(result.points, self.viewer)

    def close(self) -> None:
        self.viewer = None


class MetalPresenter:
    """Present native Metal textures without processed readback."""

    supports_config_tree = False

    @classmethod
    def unavailable_reason(cls) -> str:
        if sys.platform != 'darwin':
            return 'Metal presentation is only available on macOS'
        try:
            importlib.import_module('.metal_display', __package__)
        except (ImportError, OSError) as exc:
            return f'Metal display dependencies are unavailable: {exc}'
        return ''

    def __init__(self, backend: Any, viewer_cfg: dict[str, Any]):
        from .metal_display import MetalDisplay
        self.backend = backend
        self.display = MetalDisplay(backend.device, backend.queue)

    def present(self, name: str, frame: Any,
                window_size: tuple[int, int], *,
                interactive: bool = False,
                mouse_callback: Any = None) -> None:
        native = frame.data
        self.display.present(
            name, native.buffer, native.width, native.height, window_size,
            owner=frame.owner)

    def poll_events(self) -> list[InputEvent]:
        return self.display.poll_events()

    def set_window_title(self, name: str, title: str) -> None:
        self.display.set_window_title(name, title)

    def close(self) -> None:
        self.display.close()
