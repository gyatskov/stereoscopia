"""Host rendering and OpenCV window presentation."""

from __future__ import annotations

from typing import Any, Callable

import cv2
import numpy as np

from ...contracts import (Buffer, DepthOptions, DisparityFrame, InputEvent,
                          MetricDepthFrame, StereoResult, ViewState)
from .base import (EVENT_CLOSE, EVENT_QUIT, EVENT_RESET, EVENT_ROTATE,
                   EVENT_ZOOM)
from .rendering import (_bgr_source, PointCloudViewer, visualize_disparity,
                        visualize_image)


def _depth_image(depth: np.ndarray, max_depth: float, mode: str,
                 color: np.ndarray | None = None) -> np.ndarray:
    if max_depth <= 0:
        raise ValueError('depth.max_depth must be positive')
    valid = np.isfinite(depth) & (depth > 0) & (depth <= max_depth)
    normalized = np.zeros(depth.shape, dtype=np.uint8)
    normalized[valid] = np.clip(
        255 - depth[valid] / max_depth * 255, 0, 255).astype(np.uint8)
    result: np.ndarray
    if mode == 'grayscale':
        result = normalized
    elif mode == 'heatmap':
        result = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
        result[~valid] = 0
    elif mode == 'color':
        if color is None:
            raise ValueError(
                'depth.display=color requires an input color image')
        source = _bgr_source(color, depth.shape)
        alpha = np.zeros(depth.shape, dtype=np.float32)
        alpha[valid] = np.clip(
            1.0 - depth[valid] / max_depth, 0.0, 1.0)
        result = (
            source.astype(np.float32) * alpha[:, :, None]
        ).round().astype(np.uint8)
        result[~valid] = 0
    else:
        raise ValueError(f'Unsupported depth display mode: {mode}')
    return result


def event_for_key(key: int) -> InputEvent | None:
    if key in (ord('q'), ord('Q'), 27):
        return InputEvent(EVENT_QUIT)
    if key in (ord('r'), ord('R')):
        return InputEvent(EVENT_RESET)
    if key in (ord('+'), ord('=')):
        return InputEvent(EVENT_ZOOM, value=1.0)
    if key in (ord('-'), ord('_')):
        return InputEvent(EVENT_ZOOM, value=-1.0)
    return None


class OpenCvFrameRenderer:
    """Render backend buffers through shared presentation helpers."""

    def __init__(self, backend: Any, viewer_cfg: dict[str, Any]):
        self.backend = backend
        self.viewer_cfg = viewer_cfg
        self.viewer: PointCloudViewer | None = PointCloudViewer(viewer_cfg)

    def render_image(self, buffer: Buffer, mode: str) -> np.ndarray:
        image = self.backend.export_host(buffer, 'bgr')
        return visualize_image(image, mode)

    def render_disparity(self, disparity: DisparityFrame, mode: str,
                         color: Buffer | None = None) -> np.ndarray:
        data = self.backend.export_host(disparity.data)
        source: np.ndarray | None = None
        if mode == 'color':
            if color is None:
                raise ValueError(
                    'disparity.display=color requires an input color image')
            source = self.backend.export_host(color, 'bgr')
        return visualize_disparity(data, mode, source)

    def render_depth(self, depth: MetricDepthFrame,
                     options: DepthOptions,
                     color: Buffer | None = None) -> np.ndarray:
        data = self.backend.export_host(depth.data)
        source: np.ndarray | None = None
        if options.display == 'color':
            if color is None:
                raise ValueError(
                    'depth.display=color requires an input color image')
            source = self.backend.export_host(color, 'bgr')
        return _depth_image(
            data, options.max_depth, options.display, source)

    def render_pointcloud(self, result: StereoResult,
                          state: ViewState) -> np.ndarray | None:
        if self.viewer is None or result.points is None:
            return None
        disparity = self.backend.export_host(result.disparity.data)
        points = self.backend.export_host(result.points.data)
        image = self.backend.export_host(result.color, 'bgr')
        if image.shape[:2] != disparity.shape:
            image = cv2.resize(
                image, (disparity.shape[1], disparity.shape[0]),
                interpolation=cv2.INTER_AREA)
        if image.ndim == 2:
            image = np.repeat(image[:, :, None], 3, axis=2)
        return self.viewer.render(image, disparity, points, state)

    def close(self) -> None:
        self.viewer = None


class OpenCvPresenter:
    """Present host frames in OpenCV windows and collect normalized events."""

    supports_config_tree = True

    def __init__(self, backend: Any, viewer_cfg: dict[str, Any]):
        self.backend = backend
        self.viewer_cfg = viewer_cfg
        self._opened: set[str] = set()
        self._interactive: set[str] = set()
        self._dragging: set[str] = set()
        self._last_mouse: dict[str, tuple[int, int]] = {}
        self._events: list[InputEvent] = []
        self._callbacks: dict[str, Callable[..., None]] = {}
        self._key_callbacks: dict[str, Callable[[int], bool]] = {}

    def present(self, name: str, frame: Any,
                window_size: tuple[int, int], *,
                interactive: bool = False,
                mouse_callback: Any = None,
                key_callback: Any = None) -> None:
        if name not in self._opened:
            cv2.namedWindow(name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(name, *window_size)
            self._opened.add(name)
        if interactive:
            if name not in self._interactive:
                self._interactive.add(name)
                self._install_mouse(name, self._mouse_callback(name))
        elif mouse_callback is not None:
            self._install_mouse(name, mouse_callback)
        if key_callback is not None:
            self._key_callbacks[name] = key_callback
        cv2.imshow(name, frame)

    def _install_mouse(self, name: str,
                       callback: Callable[..., None]) -> None:
        if self._callbacks.get(name) is callback:
            return
        cv2.setMouseCallback(name, callback)
        self._callbacks[name] = callback

    def _mouse_callback(self, name: str) -> Callable[..., None]:
        def handle(event: int, x: int, y: int, flags: int,
                   param: Any) -> None:
            if event == cv2.EVENT_LBUTTONDOWN:
                self._dragging.add(name)
                self._last_mouse[name] = (x, y)
            elif event == cv2.EVENT_LBUTTONUP:
                self._dragging.discard(name)
            elif event == cv2.EVENT_MOUSEMOVE and name in self._dragging:
                last_x, last_y = self._last_mouse.get(name, (x, y))
                dx = x - last_x
                dy = y - last_y
                self._last_mouse[name] = (x, y)
                if dx:
                    self._events.append(
                        InputEvent(EVENT_ROTATE, 'yaw', float(dx)))
                if dy:
                    self._events.append(
                        InputEvent(EVENT_ROTATE, 'pitch', float(dy)))
            elif event == cv2.EVENT_MOUSEWHEEL:
                direction = 1.0 if flags > 0 else -1.0
                self._events.append(InputEvent(EVENT_ZOOM, value=direction))
        return handle

    def poll_events(self) -> list[InputEvent]:
        key = cv2.waitKey(1) & 0xFF
        if key != 255 and not self._dispatch_key(key):
            event = event_for_key(key)
            if event is not None:
                self._events.append(event)
        for name in list(self._opened):
            try:
                visible = cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                visible = 0
            if visible >= 1:
                continue
            self._forget(name)
            self._events.append(InputEvent(EVENT_CLOSE, name=name))
        events = self._events
        self._events = []
        return events

    def _dispatch_key(self, key: int) -> bool:
        for callback in list(self._key_callbacks.values()):
            if callback(key):
                return True
        return False

    def _forget(self, name: str) -> None:
        self._opened.discard(name)
        self._interactive.discard(name)
        self._dragging.discard(name)
        self._last_mouse.pop(name, None)
        self._callbacks.pop(name, None)
        self._key_callbacks.pop(name, None)

    def set_window_title(self, name: str, title: str) -> None:
        if name in self._opened:
            cv2.setWindowTitle(name, title)

    def close(self) -> None:
        for name in list(self._opened):
            try:
                cv2.destroyWindow(name)
            except cv2.error:
                pass
        self._opened.clear()
        self._interactive.clear()
        self._dragging.clear()
        self._last_mouse.clear()
        self._callbacks.clear()
        self._key_callbacks.clear()
        self._events.clear()
