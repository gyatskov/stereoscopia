"""Shared deterministic fakes for host and pipeline tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from stereoscopia.contracts import (BackendCapabilities, Buffer, BufferRole,
                                    CapturedFrame, DenoiseOptions,
                                    DisparityFrame, DisparityOptions,
                                    FrameGeometry, HostArray, InputEvent,
                                    MedianBlurOptions, MetricDepthFrame,
                                    MorphCloseOptions, PipelinePlan,
                                    PointCloudFrame, RoiOptions, StageKind,
                                    StereoGeometry, StereoPair, TemporalOptions)


class FakeClock:
    """Deterministic replacement for ``time.perf_counter``."""

    def __init__(self, start: float = 0.0, step: float = 0.0) -> None:
        self.now = float(start)
        self.step = float(step)
        self.calls = 0

    def __call__(self) -> float:
        value = self.now
        self.now += self.step
        self.calls += 1
        return value

    def advance(self, seconds: float) -> None:
        self.now += seconds


@dataclass(frozen=True)
class TraceEntry:
    operation: str
    stage_id: str | None = None
    detail: tuple[Any, ...] = ()

    @property
    def label(self) -> str:
        name = self.operation if self.stage_id is None else (
            f'{self.stage_id}:{self.operation}')
        return name if not self.detail else f'{name}{self.detail}'


class RecordingBackend:
    """Fake ``ComputeBackend`` that records every operation in call order.

    Operations that receive typed stage options also record the owning stage
    ID.  Payloads carry only extent metadata; no image math runs.
    """

    name = 'recording'
    capabilities = BackendCapabilities(
        compute=True, presentation=False, stages=frozenset(StageKind),
        capture_layouts=frozenset({'yuyv', 'mono', 'bgr'}))

    def __init__(self, plan: PipelinePlan, geometry: StereoGeometry,
                 options: Any = None) -> None:
        self.plan = plan
        self.geometry = geometry
        self.options = options
        self.calls: list[TraceEntry] = []
        self._stage_ids = {
            id(stage.options): stage.id for stage in plan.stages}

    @classmethod
    def is_available(cls) -> bool:
        return True

    @classmethod
    def unavailable_reason(cls) -> str:
        return ''

    @property
    def trace(self) -> list[TraceEntry]:
        return list(self.calls)

    @property
    def labels(self) -> list[str]:
        return [entry.label for entry in self.calls]

    def _record(self, operation: str, *,
                options: Any = None, stage_id: str | None = None,
                detail: tuple[Any, ...] = ()) -> None:
        if stage_id is None and options is not None:
            stage_id = self._stage_ids.get(id(options))
        self.calls.append(TraceEntry(operation, stage_id, detail))

    def import_capture(self, frame: CapturedFrame) -> StereoPair:
        self._record(
            'import_capture',
            detail=(frame.spec.eye_width, frame.spec.eye_height))
        if frame.lease is not None:
            frame.lease.release()
        width = frame.spec.eye_width
        height = frame.spec.eye_height
        pair = StereoPair(
            Buffer.host(np.zeros((height, width), dtype=np.uint8),
                        BufferRole.RAW_EYE),
            Buffer.host(np.zeros((height, width), dtype=np.uint8),
                        BufferRole.RAW_EYE),
            FrameGeometry.identity(width, height),
            frame.spec, frame.sequence, frame.timestamp)
        return pair

    def import_pair(self, pair: StereoPair) -> StereoPair:
        self._record('import_pair', detail=(
            pair.geometry.width, pair.geometry.height))
        return pair

    def capture_host_buffer(self, spec: object) -> HostArray | None:
        return None

    def rectify(self, pair: StereoPair) -> StereoPair:
        self._record('rectify', detail=(
            pair.geometry.width, pair.geometry.height))
        return StereoPair(
            pair.left.with_role(BufferRole.RECTIFIED_EYE),
            pair.right.with_role(BufferRole.RECTIFIED_EYE),
            pair.geometry, pair.spec, pair.sequence, pair.timestamp)

    def _resize_buffer(self, buffer: Buffer, width: int,
                       height: int) -> Buffer:
        shape = (height, width, *buffer.shape[2:])
        data = np.zeros(shape, dtype=buffer.data.dtype)
        return Buffer.host(
            data, buffer.layout.role, buffer.layout.channel_order)

    def resize_pair(self, pair: StereoPair, width: int,
                    height: int) -> StereoPair:
        self._record('resize_pair', detail=(width, height))
        return StereoPair(
            self._resize_buffer(pair.left, width, height),
            self._resize_buffer(pair.right, width, height),
            pair.geometry.rescaled(width, height),
            pair.spec, pair.sequence, pair.timestamp)

    def resize_disparity(self, disparity: DisparityFrame, width: int,
                         height: int) -> DisparityFrame:
        self._record('resize_disparity', detail=(width, height))
        data = Buffer.host(
            np.zeros((height, width), dtype=np.float32),
            BufferRole.DISPARITY)
        return DisparityFrame(
            data, disparity.geometry.rescaled(width, height),
            self._mask(data))

    def resize_buffer(self, buffer: Buffer, width: int,
                      height: int) -> Buffer:
        self._record('resize_buffer', detail=(width, height))
        return self._resize_buffer(buffer, width, height)

    def crop(self, buffer: Buffer, top: int, left: int, right: int,
             bottom: int) -> Buffer:
        self._record('crop', detail=(top, left, right, bottom))
        width, height = buffer.extent
        shape = (height - top - bottom, width - left - right,
                 *buffer.shape[2:])
        data = np.zeros(shape, dtype=buffer.data.dtype)
        return Buffer.host(
            data, buffer.layout.role, buffer.layout.channel_order)

    def denoise(self, buffer: Buffer, options: DenoiseOptions) -> Buffer:
        self._record('denoise', options=options,
                     detail=(options.h,))
        return buffer

    def median_blur(self, buffer: Buffer,
                    options: MedianBlurOptions) -> Buffer:
        self._record('median_blur', options=options,
                     detail=(options.ksize,))
        return buffer

    def _mask(self, buffer: Buffer) -> Buffer:
        width, height = buffer.extent
        return Buffer.host(
            np.zeros((height, width), dtype=bool), BufferRole.VALIDITY)

    def validity_mask(self, buffer: Buffer) -> Buffer:
        self._record('validity_mask', detail=buffer.extent)
        return self._mask(buffer)

    def morph_close(self, disparity: DisparityFrame,
                    options: MorphCloseOptions) -> DisparityFrame:
        self._record('morph_close', options=options)
        return DisparityFrame(
            disparity.data, disparity.geometry, self._mask(disparity.data))

    def temporal(self, stage_id: str, disparity: DisparityFrame,
                 options: TemporalOptions) -> DisparityFrame:
        self._record(
            'temporal', options=options, stage_id=stage_id,
            detail=(options.method,))
        return DisparityFrame(
            disparity.data, disparity.geometry, self._mask(disparity.data))

    def filter_points(self, points: PointCloudFrame,
                      options: RoiOptions) -> PointCloudFrame:
        self._record('filter_points', options=options)
        width, height = points.data.extent
        return PointCloudFrame(
            points.data, points.geometry,
            Buffer.host(
                np.zeros((height, width), dtype=bool),
                BufferRole.VALIDITY))

    def match(self, pair: StereoPair,
              options: DisparityOptions) -> DisparityFrame:
        self._record('match', options=options)
        width, height = pair.geometry.width, pair.geometry.height
        data = Buffer.host(
            np.zeros((height, width), dtype=np.float32),
            BufferRole.DISPARITY)
        return DisparityFrame(
            data, pair.geometry, self._mask(data))

    def metric_depth(self, disparity: DisparityFrame,
                     geometry: StereoGeometry) -> MetricDepthFrame:
        self._record('metric_depth')
        width, height = disparity.geometry.width, disparity.geometry.height
        data = Buffer.host(
            np.zeros((height, width), dtype=np.float32), BufferRole.DEPTH)
        return MetricDepthFrame(
            data, disparity.geometry, self._mask(data))

    def reproject(self, disparity: DisparityFrame,
                  geometry: StereoGeometry) -> PointCloudFrame:
        self._record('reproject')
        width, height = disparity.geometry.width, disparity.geometry.height
        data = Buffer.host(
            np.zeros((height, width, 3), dtype=np.float32),
            BufferRole.POINTS, 'xyz')
        return PointCloudFrame(
            data, disparity.geometry, self._mask(disparity.data))

    def export_host(self, buffer: Buffer,
                    color_order: str | None = None) -> HostArray:
        self._record('export_host')
        return np.ascontiguousarray(buffer.data)

    def reset(self) -> None:
        self._record('reset')

    def synchronize(self) -> None:
        self._record('synchronize')

    def close(self) -> None:
        self._record('close')


class RecordingRenderer:
    """Renderer fake that records the buffers it was asked to draw."""

    def __init__(self, backend: Any = None, viewer_cfg: Any = None) -> None:
        self.backend = backend
        self.viewer_cfg = viewer_cfg
        self.images: list[tuple[Any, str]] = []
        self.depth: list[tuple[Any, Any]] = []
        self.disparity: list[tuple[Any, str]] = []
        self.pointclouds: list[tuple[Any, Any]] = []
        self.closed = 0

    def render_image(self, buffer: Any, mode: str) -> str:
        self.images.append((buffer, mode))
        return f'image:{mode}'

    def render_disparity(self, disparity: Any, mode: str,
                         color: Any = None) -> str:
        self.disparity.append((disparity, mode))
        return f'disparity:{mode}'

    def render_depth(self, depth: Any, options: Any,
                     color: Any = None) -> str:
        self.depth.append((depth, options))
        return 'depth'

    def render_pointcloud(self, result: Any, state: Any) -> str:
        self.pointclouds.append((result, state))
        return 'pointcloud'

    def close(self) -> None:
        self.closed += 1


class RecordingPresenter:
    """Presenter fake that records presentation, titles, saves and closure."""

    supports_config_tree = True

    def __init__(self, backend: Any = None, viewer_cfg: Any = None) -> None:
        self.backend = backend
        self.viewer_cfg = viewer_cfg
        self.presented: list[tuple[str, Any]] = []
        self.titles: list[tuple[str, str]] = []
        self.events: list[InputEvent] = []
        self.closed = 0

    def present(self, name: str, frame: Any,
                window_size: tuple[int, int], *,
                interactive: bool = False,
                mouse_callback: Any = None,
                key_callback: Any = None) -> None:
        self.presented.append((name, frame))

    def poll_events(self) -> list[InputEvent]:
        events = self.events
        self.events = []
        return events

    def set_window_title(self, name: str, title: str) -> None:
        self.titles.append((name, title))

    def close(self) -> None:
        self.closed += 1


class ScriptedCapture:
    """Raw capture fake yielding a fixed list of frames."""

    def __init__(self, frames: list[np.ndarray],
                 events: list[str] | None = None) -> None:
        self.frames = list(frames)
        self.events = [] if events is None else events
        self.released = 0

    def read(self) -> tuple[bool, np.ndarray]:
        if not self.frames:
            return False, np.zeros((1, 1), dtype=np.uint8)
        return True, self.frames.pop(0)

    def release(self) -> None:
        self.released += 1
        self.events.append('capture-release')


class RecordingWriter:
    """Video writer fake recording payloads and release count."""

    def __init__(self, opened: bool = True) -> None:
        self.opened = opened
        self.frames: list[np.ndarray] = []
        self.released = 0

    def isOpened(self) -> bool:
        return self.opened

    def write(self, frame: np.ndarray) -> None:
        self.frames.append(np.array(frame, copy=True))

    def release(self) -> None:
        self.released += 1
