from __future__ import annotations

import threading
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import cv2
import numpy as np
import pytest

import stereoscopia.camera as camera_module
import stereoscopia.session as session_module
from stereoscopia.backends.capture import capture_buffer, split_capture
from stereoscopia.camera import (OpenCvCameraSource, camera_frame_for_video,
                                 capture_spec, negotiated_fourcc, open_camera,
                                 open_video_writer, raw_capture_shape)
from stereoscopia.contracts import CaptureLease, CaptureOptions

from .runtime import build_pipeline
from .synthetic import (CAPTURE_WIDTH, FRAME_HEIGHT, scenario_config,
                        synthetic_pair)


class FakeCapture:
    def __init__(self, opened: bool,
                 properties: dict[int, float] | None = None) -> None:
        self.opened = opened
        self.properties = {} if properties is None else properties
        self.requests: dict[int, Any] = {}
        self.released = False

    def isOpened(self) -> bool:
        return self.opened

    def set(self, property_: int, value: Any) -> bool:
        self.requests[property_] = value
        return True

    def get(self, property_: int) -> float:
        return self.properties.get(property_, 640.0)

    def release(self) -> None:
        self.released = True


class FrameCapture:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self.frames = frames
        self.released = False

    def read(self) -> tuple[bool, np.ndarray]:
        if not self.frames:
            return False, np.zeros((1, 1), dtype=np.uint8)
        return True, self.frames.pop(0)

    def release(self) -> None:
        self.released = True


class FakeWriter:
    def __init__(self) -> None:
        self.released = False

    def isOpened(self) -> bool:
        return False

    def release(self) -> None:
        self.released = True


class FakeWriterFactory:
    fourcc = staticmethod(lambda *_args: 'FOUR')

    def __init__(self, writer: FakeWriter) -> None:
        self.writer = writer

    def __call__(self, *_args: Any) -> FakeWriter:
        return self.writer


def test_open_camera_rejects_a_closed_device(
        monkeypatch: pytest.MonkeyPatch) -> None:
    capture = FakeCapture(opened=False)
    monkeypatch.setattr(
        camera_module, '_open_capture', lambda index: capture)
    monkeypatch.setattr(
        camera_module, 'query_camera_modes', lambda index: {})

    with pytest.raises(RuntimeError, match='open camera'):
        open_camera({
            'index': 0, 'width': 640, 'height': 240,
            'fps': 30.0, 'fourcc': 'YUYV'})

    assert capture.released


def fourcc_value(code: str) -> float:
    return float(sum(
        ord(char) << (8 * index) for index, char in enumerate(code)))


def test_open_camera_reports_negotiated_dimensions_and_format(
        monkeypatch: pytest.MonkeyPatch) -> None:
    capture = FakeCapture(True, {
        cv2.CAP_PROP_FRAME_WIDTH: 1280.0,
        cv2.CAP_PROP_FRAME_HEIGHT: 720.0,
        cv2.CAP_PROP_FPS: 60.0,
        cv2.CAP_PROP_FOURCC: fourcc_value('MJPG'),
    })
    monkeypatch.setattr(
        camera_module, '_open_capture', lambda index: capture)
    monkeypatch.setattr(
        camera_module, 'query_camera_modes', lambda index: {})

    cam, width, height, fps = open_camera({
        'index': 0, 'width': 640, 'height': 240,
        'fps': 30.0, 'fourcc': 'YUYV'})

    assert (width, height, fps) == (1280, 720, 60.0)
    assert capture.requests[cv2.CAP_PROP_FRAME_WIDTH] == 640
    assert capture.requests[cv2.CAP_PROP_FRAME_HEIGHT] == 240
    assert capture.requests[cv2.CAP_PROP_FPS] == 30.0
    assert negotiated_fourcc(cam, 'YUYV') == 'MJPG'


def test_capture_spec_records_the_negotiated_format_and_adapter() -> None:
    options = CaptureOptions(width=640, height=240, fourcc='YUYV')
    spec = capture_spec(options, 1280, 720, 'MJPG', negotiated_fps=60.0)
    frame = capture_buffer(np.zeros((720, 1280, 3), dtype=np.uint8), spec)

    assert spec.fourcc == 'MJPG'
    assert spec.requested_fourcc == 'YUYV'
    assert spec.width == 1280
    assert spec.height == 720
    assert spec.fps == 60.0
    assert spec.eye_width == 640
    assert frame.spec.raw_shape == (720, 1280, 3)
    assert frame.spec.adapter == 'bgr'


def test_camera_source_uses_the_negotiated_format(
        monkeypatch: pytest.MonkeyPatch) -> None:
    capture = FakeCapture(True, {
        cv2.CAP_PROP_FRAME_WIDTH: 1280.0,
        cv2.CAP_PROP_FRAME_HEIGHT: 720.0,
        cv2.CAP_PROP_FPS: 60.0,
        cv2.CAP_PROP_FOURCC: fourcc_value('MJPG'),
    })
    monkeypatch.setattr(
        camera_module, '_open_capture', lambda index: capture)
    monkeypatch.setattr(
        camera_module, 'query_camera_modes', lambda index: {})

    options = CaptureOptions(width=640, height=240, fourcc='YUYV')
    cam, width, height, fps = open_camera({
        'index': options.index,
        'width': options.width,
        'height': options.height,
        'fps': options.fps,
        'fourcc': options.fourcc,
    })
    spec = capture_spec(
        options, width, height,
        negotiated_format=negotiated_fourcc(cam, options.fourcc),
        negotiated_fps=fps)
    source = OpenCvCameraSource(cast(Any, cam), spec)

    assert source.spec.width == 1280
    assert source.spec.height == 720
    assert source.spec.fps == 60.0
    assert source.spec.fourcc == 'MJPG'
    assert source.spec.requested_fourcc == 'YUYV'
    source.release()


@pytest.mark.parametrize(
    ('fourcc', 'shape', 'adapter'),
    (('YUYV', (2, 4, 2), 'yuyv-2lane'),
     ('YUYV', (2, 8), 'yuyv-packed'),
     ('YUYV', (3, 4), 'yuyv-planar'),
     ('YUYV', (2, 4), 'gray'),
     ('YUYV', (2, 4, 3), 'bgr'),
     ('MJPG', (2, 4, 3), 'bgr'),
     ('MONO', (2, 4), 'gray'),
     ('MONO', (2, 4, 1), 'gray'),
     ('NV12', (1, 12), 'nv12-planar'),
     ('I420', (3, 4), 'i420-planar')))
def test_capture_buffer_records_the_validated_adapter(
        fourcc: str, shape: tuple[int, ...], adapter: str) -> None:
    spec = capture_spec(
        CaptureOptions(width=4, height=2, fourcc=fourcc), 4, 2)
    frame = capture_buffer(np.zeros(shape, dtype=np.uint8), spec)

    assert frame.spec.raw_shape == shape
    assert frame.spec.adapter == adapter


def test_planar_yuv_capture_splits_the_luma_plane() -> None:
    width, height = 8, 4
    spec = capture_spec(
        CaptureOptions(width=width, height=height, fourcc='NV12'),
        width, height)
    luma = np.arange(width * height, dtype=np.uint8).reshape(height, width)
    raw = np.concatenate((
        luma.reshape(-1),
        np.full(width * height // 2, 128, dtype=np.uint8),
    )).reshape(1, -1)

    frame = capture_buffer(raw, spec)
    left, right = split_capture(frame)

    assert raw_capture_shape(spec) == (height * 3 // 2, width)
    assert frame.spec.adapter == 'nv12-planar'
    assert frame.buffer.layout.channel_order == 'yuv420'
    np.testing.assert_array_equal(left, luma[:, :width // 2])
    np.testing.assert_array_equal(right, luma[:, width // 2:])


def test_camera_frame_for_video_converts_planar_nv12() -> None:
    raw = np.zeros((1, 4 * 2 * 3 // 2), dtype=np.uint8)

    frame = camera_frame_for_video(
        raw, {'width': 4, 'height': 2, 'fourcc': 'NV12'})

    assert frame.shape == (2, 4, 3)


def test_capture_buffer_rejects_a_changed_adapter() -> None:
    spec = capture_spec(
        CaptureOptions(width=4, height=2, fourcc='YUYV'), 4, 2)
    frame = capture_buffer(np.zeros((2, 4), dtype=np.uint8), spec)
    changed = replace(frame.spec, adapter='yuyv-packed')

    with pytest.raises(ValueError, match='adapter changed'):
        capture_buffer(np.zeros((2, 4), dtype=np.uint8), changed)


def test_capture_buffer_rejects_layout_mismatch() -> None:
    spec = capture_spec(
        CaptureOptions(width=640, height=240, fourcc='YUYV'), 640, 240)
    _ = capture_buffer(np.zeros((240, 640), dtype=np.uint8), spec)

    with pytest.raises(ValueError, match='capture frame'):
        capture_buffer(np.zeros((240, 638), dtype=np.uint8), spec)


def test_capture_buffer_rejects_changed_channel_layout() -> None:
    spec = capture_spec(
        CaptureOptions(width=640, height=240, fourcc='BGR3'), 640, 240)
    _ = capture_buffer(np.zeros((240, 640, 3), dtype=np.uint8), spec)

    with pytest.raises(ValueError, match='capture frame'):
        capture_buffer(np.zeros((240, 640), dtype=np.uint8), spec)


def test_capture_buffer_accepts_decoded_bgr_for_mjpg() -> None:
    spec = capture_spec(
        CaptureOptions(width=640, height=240, fourcc='MJPG'), 640, 240)
    frame = capture_buffer(np.zeros((240, 640, 3), dtype=np.uint8), spec)

    assert frame.buffer.layout.channel_order == 'bgr'


def test_capture_spec_records_the_validated_raw_shape() -> None:
    spec = capture_spec(
        CaptureOptions(width=640, height=240, fourcc='YUYV'), 640, 240)
    frame = capture_buffer(np.zeros((240, 640, 2), dtype=np.uint8), spec)

    assert frame.spec.raw_shape == (240, 640, 2)


def test_camera_source_rejects_a_first_frame_layout_mismatch() -> None:
    spec = capture_spec(
        CaptureOptions(width=4, height=2, fourcc='YUYV'), 4, 2)
    source = OpenCvCameraSource(
        cast(Any, FrameCapture([np.zeros((2, 3), dtype=np.uint8)])), spec)

    with pytest.raises(ValueError, match='capture frame'):
        source.read()


def test_camera_source_rejects_a_midstream_layout_change() -> None:
    spec = capture_spec(
        CaptureOptions(width=4, height=2, fourcc='YUYV'), 4, 2)
    source = OpenCvCameraSource(
        cast(Any, FrameCapture([
            np.zeros((2, 4), dtype=np.uint8),
            np.zeros((2, 4, 2), dtype=np.uint8),
        ])),
        spec)

    first = source.read()
    assert first is not None
    assert first.spec.raw_shape == (2, 4)
    with pytest.raises(ValueError, match='changed mid-stream'):
        source.read()


def test_capture_lease_release_is_atomic_across_threads() -> None:
    barrier = threading.Barrier(9)
    releases: list[int] = []
    lease = CaptureLease(lambda: releases.append(1))

    def release() -> None:
        barrier.wait()
        lease.release()

    threads = [threading.Thread(target=release) for _ in range(8)]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join()

    assert releases == [1]
    lease.release()
    assert releases == [1]


def test_capture_buffers_are_reused_only_after_the_lease_releases() -> None:
    spec = capture_spec(
        CaptureOptions(width=4, height=2, fourcc='YUYV'), 4, 2)
    frames = [
        np.full((2, 4), index, dtype=np.uint8) for index in range(3)]
    allocated: list[np.ndarray] = []

    def allocate(_spec: Any) -> np.ndarray:
        array = np.empty((2, 4), dtype=np.uint8)
        allocated.append(array)
        return array

    source = OpenCvCameraSource(
        cast(Any, FrameCapture(frames)), spec, allocate)
    first = source.read()
    second = source.read()
    assert first is not None and first.lease is not None
    assert second is not None and second.lease is not None
    assert len(allocated) == 2
    assert first.buffer.data is not second.buffer.data

    first.lease.release()
    third = source.read()
    assert third is not None
    assert len(allocated) == 2
    assert third.buffer.data is first.buffer.data


def test_cpu_import_releases_the_capture_lease() -> None:
    spec = capture_spec(
        CaptureOptions(width=4, height=2, fourcc='YUYV'), 4, 2)
    frames = [
        np.full((2, 4), index, dtype=np.uint8) for index in range(2)]
    allocated: list[np.ndarray] = []

    def allocate(_spec: Any) -> np.ndarray:
        array = np.empty((2, 4), dtype=np.uint8)
        allocated.append(array)
        return array

    cfg = scenario_config('baseline')
    _, backend = build_pipeline(cfg)
    try:
        source = OpenCvCameraSource(
            cast(Any, FrameCapture(frames)), spec, allocate)
        first = source.read()
        assert first is not None and first.lease is not None
        pair = backend.import_capture(first)
        assert first.lease.released

        second = source.read()
        assert second is not None
        assert len(allocated) == 1
        assert second.buffer.data is first.buffer.data
        assert pair.left.data.dtype == np.uint8
        assert pair.left.data.shape == (2, 2)
    finally:
        backend.close()


def test_pipeline_result_and_snapshot_survive_capture_reuse() -> None:
    cfg = scenario_config('baseline')
    pipeline, backend = build_pipeline(cfg)
    left, right = synthetic_pair()
    first_frame = np.hstack((left, right))
    second_frame = np.flip(first_frame, axis=1).copy()
    spec = capture_spec(
        CaptureOptions(width=CAPTURE_WIDTH, height=FRAME_HEIGHT,
                       fourcc='YUYV'), CAPTURE_WIDTH, FRAME_HEIGHT)
    allocated: list[np.ndarray] = []

    def allocate(_spec: Any) -> np.ndarray:
        array = np.empty(
            (FRAME_HEIGHT, CAPTURE_WIDTH), dtype=np.uint8)
        allocated.append(array)
        return array

    try:
        source = OpenCvCameraSource(
            cast(Any, FrameCapture([first_frame, second_frame])),
            spec, allocate)
        first = source.read()
        assert first is not None and first.lease is not None
        first_result = pipeline.run(first)
        assert first.lease.released
        left_payload = first_result.left.data.copy()
        disparity_payload = first_result.disparity.data.data.copy()
        depth = first_result.depth
        assert depth is not None
        depth_payload = depth.data.data.copy()
        snapshot = backend.export_host(first_result.left, 'bgr')

        second = source.read()
        assert second is not None
        assert second.buffer.data is first.buffer.data
        assert not np.array_equal(second.buffer.data, first_frame)
        second_result = pipeline.run(second)

        assert second_result.left.data is not first_result.left.data
        assert np.array_equal(first_result.left.data, left_payload)
        assert np.array_equal(
            first_result.disparity.data.data, disparity_payload)
        assert np.array_equal(depth.data.data, depth_payload)
        assert np.array_equal(
            backend.export_host(first_result.left, 'bgr'), snapshot)
    finally:
        backend.close()


def test_video_writer_open_failure_is_reported(
        monkeypatch: pytest.MonkeyPatch) -> None:
    writer = FakeWriter()
    monkeypatch.setattr(
        camera_module.cv2, 'VideoWriter', FakeWriterFactory(writer))

    with pytest.raises(RuntimeError, match='video writer'):
        open_video_writer('out.mp4', 'mp4v', 30.0, (640, 240))

    assert writer.released


def test_static_backend_options_are_compiled_before_camera_open(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    provider = SimpleNamespace(
        name='fake',
        is_available=lambda: True,
        unavailable_reason=lambda: '',
        capabilities=SimpleNamespace(presentation=False),
        load_renderer=lambda: None,
        load_presenter=lambda: None,
    )
    monkeypatch.setattr(
        session_module, 'get_backend', lambda name: provider)

    def invalid_options(_cfg: object) -> None:
        raise ValueError('bad backend options')

    monkeypatch.setattr(
        session_module, 'compile_backend_options', invalid_options)
    monkeypatch.setattr(
        session_module, 'open_camera',
        lambda capture_cfg: events.append('camera-open'))

    with pytest.raises(ValueError, match='bad backend options'):
        session_module.StereoSession(scenario_config('baseline'), 'fake')

    assert events == []
