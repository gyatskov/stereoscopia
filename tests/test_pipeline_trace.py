"""Structural pipeline traces and deterministic host-resource tests."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

import stereoscopia.session as session_module
from stereoscopia.calibration import build_geometry
from stereoscopia.config import pipeline_plan
from stereoscopia.contracts import (Buffer, BufferRole, CapturedFrame,
                                    PipelinePlan, StereoGeometry, StereoPair)
from stereoscopia.pipeline import Pipeline
from stereoscopia.session import StereoSession

from . import fakes
from .runtime import capture_spec, stereo_pair
from .synthetic import (CAPTURE_WIDTH, FRAME_HEIGHT, FRAME_WIDTH,
                        IDEAL_CALIBRATION, disparity_stage, scenario_config)


def capture_stage(fourcc: str = 'BGR3') -> dict[str, Any]:
    return {'capture': {
        'index': 0, 'width': CAPTURE_WIDTH, 'height': FRAME_HEIGHT,
        'fps': 30, 'fourcc': fourcc}}


def depth_stage(mode: str = 'image') -> dict[str, Any]:
    return {'depth': {'window': 'depth', 'mode': mode,
                      'display': 'grayscale', 'max_depth': 5.0}}


def geometry() -> StereoGeometry:
    return build_geometry(IDEAL_CALIBRATION, CAPTURE_WIDTH, FRAME_HEIGHT)


def ordered_plan() -> PipelinePlan:
    cfg = scenario_config('baseline')
    cfg['pipeline'] = [
        capture_stage(),
        {'roi': {'enabled': True, 'top': 1, 'left': 2,
                 'right': 3, 'bottom': 4}},
        {'denoising': {'enabled': True, 'h': 2.0}},
        {'downsample': {'enabled': True, 'scale': 0.5}},
        {'disparity': disparity_stage()},
        {'median_blur': {'enabled': True, 'ksize': 3}},
        {'roi': {'enabled': True, 'top': 1, 'left': 1,
                 'right': 1, 'bottom': 1}},
        {'upsample': {'enabled': True}},
        depth_stage(),
    ]
    return pipeline_plan(cfg)


def prepared_pair() -> StereoPair:
    return stereo_pair(
        np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8),
        np.zeros((FRAME_HEIGHT, FRAME_WIDTH), dtype=np.uint8))


def captured_frame() -> CapturedFrame:
    spec = capture_spec(CAPTURE_WIDTH, FRAME_HEIGHT)
    return CapturedFrame(
        spec,
        Buffer.host(
            np.zeros((FRAME_HEIGHT, CAPTURE_WIDTH), dtype=np.uint8),
            BufferRole.RAW_EYE))


def run_trace(plan: PipelinePlan,
              source: CapturedFrame | StereoPair) -> fakes.RecordingBackend:
    stereo_geometry = geometry()
    backend = fakes.RecordingBackend(plan, stereo_geometry)
    Pipeline(plan, backend, stereo_geometry).run(source)
    return backend


def test_operation_trace_keeps_noncommuting_crop_filter_resize_order() -> None:
    backend = run_trace(ordered_plan(), prepared_pair())

    assert backend.labels == [
        'import_pair(320, 240)',
        'rectify(320, 240)',
        'crop(1, 2, 3, 4)',
        'crop(1, 2, 3, 4)',
        'crop(1, 2, 3, 4)',
        'denoising:2:denoise(2.0,)',
        'denoising:2:denoise(2.0,)',
        'denoising:2:denoise(2.0,)',
        'resize_pair(158, 118)',
        'resize_buffer(158, 118)',
        'disparity:4:match',
        'median_blur:5:median_blur(3,)',
        'validity_mask(158, 118)',
        'crop(1, 1, 1, 1)',
        'crop(1, 1, 1, 1)',
        'crop(1, 1, 1, 1)',
        'resize_disparity(311, 231)',
        'resize_buffer(311, 231)',
        'metric_depth',
    ]


def test_prepared_pair_skips_decode_but_still_rectifies_and_effects() -> None:
    plan = ordered_plan()
    captured_backend = run_trace(plan, captured_frame())
    pair_backend = run_trace(plan, prepared_pair())

    assert captured_backend.labels[0] == 'import_capture(320, 240)'
    assert pair_backend.labels[0] == 'import_pair(320, 240)'
    assert captured_backend.labels[1] == 'rectify(320, 240)'
    assert captured_backend.labels[1:] == pair_backend.labels[1:]
    assert any(label.startswith('denoising:2:denoise')
               for label in pair_backend.labels)


def test_repeated_and_temporal_stages_record_their_own_stage_ids() -> None:
    cfg = scenario_config('baseline')
    cfg['pipeline'] = [
        capture_stage(),
        {'denoising': {'enabled': True, 'h': 1.0}},
        {'denoising': {'enabled': True, 'h': 2.0}},
        {'disparity': disparity_stage()},
        {'temporal': {'enabled': True, 'method': 'ema', 'alpha': 0.5}},
        {'temporal': {'enabled': True, 'method': 'median', 'window': 3}},
        depth_stage(),
    ]
    backend = run_trace(pipeline_plan(cfg), prepared_pair())

    denoise = [entry for entry in backend.trace
               if entry.operation == 'denoise']
    assert [entry.stage_id for entry in denoise] == (
        ['denoising:1'] * 3 + ['denoising:2'] * 3)
    assert [entry.detail for entry in denoise] == (
        [(1.0,)] * 3 + [(2.0,)] * 3)

    temporal = [entry for entry in backend.trace
                if entry.operation == 'temporal']
    assert [entry.stage_id for entry in temporal] == [
        'temporal:4', 'temporal:5']


def test_trace_changes_when_effect_order_changes() -> None:
    denoise = {'denoising': {'enabled': True, 'h': 1.0}}
    median = {'median_blur': {'enabled': True, 'ksize': 3}}
    traces: list[list[str]] = []
    for effects in ([denoise, median], [median, denoise]):
        cfg = scenario_config('baseline')
        cfg['pipeline'] = [
            capture_stage(), *effects,
            {'disparity': disparity_stage()}, depth_stage()]
        traces.append(run_trace(pipeline_plan(cfg), prepared_pair()).labels)

    assert traces[0] != traces[1]
    first_difference = next(
        index for index, pair in enumerate(zip(*traces)) if pair[0] != pair[1])
    assert first_difference == 2


def test_session_uses_an_injected_clock_writer_and_presenter(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    created: list[fakes.RecordingBackend] = []
    raw = np.zeros((FRAME_HEIGHT, CAPTURE_WIDTH, 3), dtype=np.uint8)
    capture = fakes.ScriptedCapture([raw], events)
    writer = fakes.RecordingWriter()

    provider = SimpleNamespace(
        name='recording',
        is_available=lambda: True,
        unavailable_reason=lambda: '',
        capabilities=SimpleNamespace(presentation=False),
        load_renderer=lambda: None,
        load_presenter=lambda: None,
    )

    def open_camera(_capture_cfg: object) -> tuple[Any, int, int, float]:
        events.append('camera-open')
        return capture, CAPTURE_WIDTH, FRAME_HEIGHT, 30.0

    def create_backend(_name: str, plan: PipelinePlan,
                       stereo_geometry: Any,
                       options: Any) -> fakes.RecordingBackend:
        backend = fakes.RecordingBackend(plan, stereo_geometry, options)
        created.append(backend)
        return backend

    def open_writer(*_args: object) -> fakes.RecordingWriter:
        events.append('writer-open')
        return writer

    monkeypatch.setattr(
        session_module, 'get_backend', lambda _name: provider)
    monkeypatch.setattr(session_module, 'create_backend', create_backend)
    monkeypatch.setattr(session_module, 'open_camera', open_camera)
    monkeypatch.setattr(session_module, 'open_video_writer', open_writer)
    monkeypatch.setattr(
        session_module, 'OpenCvFrameRenderer', fakes.RecordingRenderer)
    monkeypatch.setattr(
        session_module, 'OpenCvPresenter', fakes.RecordingPresenter)

    cfg = scenario_config('baseline')
    cfg['pipeline'] = [capture_stage(), {'disparity': disparity_stage()},
                       depth_stage()]
    cfg['video'] = {'output': 'out.avi', 'fourcc': 'MJPG', 'fps': 30.0}
    cfg['config_tree'] = {'enabled': False}
    clock = fakes.FakeClock(step=0.25)

    session = StereoSession(cfg, 'recording', clock=clock)
    session.run()

    presenter = cast(fakes.RecordingPresenter, session.presenter)
    renderer = cast(fakes.RecordingRenderer, session.renderer)
    assert presenter.titles == [('depth', 'depth [2.0 FPS]')]
    assert presenter.presented[0][0] == 'depth'
    assert renderer.depth
    assert len(writer.frames) == 1
    assert writer.frames[0].shape == (FRAME_HEIGHT, CAPTURE_WIDTH, 3)
    assert [entry.operation for entry in created[0].trace][:3] == [
        'import_capture', 'rectify', 'match']

    session.close()

    assert writer.released == 1
    assert presenter.closed == 1
    assert renderer.closed == 1
    assert capture.released == 1
    assert created[0].trace[-2].operation == 'synchronize'
    assert created[0].trace[-1].operation == 'close'
