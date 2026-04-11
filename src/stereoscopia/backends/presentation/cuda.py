"""CUDA native rendering and presentation adapters."""

from __future__ import annotations

from typing import Any

from ...contracts import (Buffer, DepthOptions, DisparityFrame, InputEvent,
                          MetricDepthFrame, StereoResult, ViewState)
from .cuda_display import CudaOpenGLDisplay
from .opencv import OpenCvPresenter


class CudaPointCloudViewer:
    def __init__(self, cfg: dict[str, Any],
                 state: ViewState | None = None):
        self.cfg = cfg
        self.state = state or ViewState(
            distance=float(cfg['camera_distance']))
        self.roi_bounds: list[tuple[Any, Any]] = []
        self.source: Buffer | None = None


class CudaFrameRenderer:
    """Render CUDA buffers and point clouds natively."""

    def __init__(self, backend: Any, viewer_cfg: dict[str, Any]):
        self.backend = backend
        self.viewer: CudaPointCloudViewer | None = CudaPointCloudViewer(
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
        self.viewer.source = result.color
        return self.backend.render_pointcloud(result.points, self.viewer)

    def close(self) -> None:
        self.viewer = None


class CudaPresenter:
    """Present CUDA frames natively and host-rendered clouds with OpenCV."""

    supports_config_tree = False

    @classmethod
    def unavailable_reason(cls) -> str:
        return CudaOpenGLDisplay.unavailable_reason()

    @classmethod
    def preflight_device(cls, device_index: int | None) -> bool:
        return CudaOpenGLDisplay.probe_device(device_index)

    def __init__(self, backend: Any, viewer_cfg: dict[str, Any]):
        self.backend = backend
        self.host = OpenCvPresenter(backend, viewer_cfg)
        device = getattr(backend, 'device', None)
        device_index = getattr(device, 'index', None)
        self.display = CudaOpenGLDisplay(1280, 720, device_index)

    @staticmethod
    def _native(frame: Any) -> bool:
        return (isinstance(frame, Buffer) and
                frame.layout.device != 'host')

    def present(self, name: str, frame: Any,
                window_size: tuple[int, int], *,
                interactive: bool = False,
                mouse_callback: Any = None) -> None:
        if self._native(frame):
            self.display.present(name, frame.data)
            return
        self.host.present(
            name, frame, window_size, interactive=interactive,
            mouse_callback=mouse_callback)

    def poll_events(self) -> list[InputEvent]:
        return self.display.poll_events() + self.host.poll_events()

    def set_window_title(self, name: str, title: str) -> None:
        self.display.set_window_title(name, title)
        self.host.set_window_title(name, title)

    def close(self) -> None:
        self.display.close()
        self.host.close()
