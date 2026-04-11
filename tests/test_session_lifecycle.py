from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import stereoscopia.__main__ as main_module
import stereoscopia.app as app_module
import stereoscopia.session as session_module
from stereoscopia.app import StereoApp, run as run_app
from stereoscopia.backends.opencv_cpu import OpenCvCpuBackend
from stereoscopia.backends.presentation.base import EVENT_ZOOM
from stereoscopia.contracts import InputEvent
from stereoscopia.session import StereoSession

from .synthetic import (CAPTURE_WIDTH, FRAME_HEIGHT, scenario_config,
                        synthetic_pair)


class FakeCamera:
    def __init__(self, events: list[str],
                 fail_release: bool = False,
                 interrupt: bool = False) -> None:
        self.events = events
        self.fail_release = fail_release
        self.interrupt = interrupt

    def read(self) -> tuple[bool, np.ndarray]:
        if self.interrupt:
            raise KeyboardInterrupt
        return False, np.zeros((1, 1), dtype=np.uint8)

    def release(self) -> None:
        self.events.append('camera-release')
        if self.fail_release:
            raise RuntimeError('camera release failed')


class FakeBackend:
    name = 'fake'

    def __init__(self, events: list[str], *,
                 fail_capture: bool = False,
                 fail_close: bool = False) -> None:
        self.events = events
        self.fail_capture = fail_capture
        self.fail_close = fail_close

    def capture_host_buffer(self, _spec: Any) -> None:
        if self.fail_capture:
            raise RuntimeError('capture allocation failed')
        return None

    def synchronize(self) -> None:
        self.events.append('synchronize')

    def close(self) -> None:
        self.events.append('backend-close')
        if self.fail_close:
            raise RuntimeError('backend close failed')


class FakeRenderer:
    def __init__(self, _backend: Any, _viewer_cfg: Any,
                 events: list[str] | None = None,
                 fail_close: bool = False) -> None:
        self.events = events
        self.fail_close = fail_close
        if self.events is not None:
            self.events.append('renderer-init')

    def render_image(self, _buffer: object, _mode: str) -> str:
        return 'image'

    def render_disparity(self, _disparity: object, _mode: str,
                         _color: object = None) -> str:
        return 'disparity'

    def render_depth(self, _depth: object, _options: object,
                     _color: object = None) -> str:
        return 'depth'

    def render_pointcloud(self, _result: object, _state: object) -> str:
        return 'cloud'

    def close(self) -> None:
        if self.events is not None:
            self.events.append('renderer-close')
        if self.fail_close:
            raise RuntimeError('renderer close failed')


class FakePresenter:
    supports_config_tree = False

    def __init__(self, _backend: Any, _viewer_cfg: Any,
                 events: list[str] | None = None,
                 fail_close: bool = False) -> None:
        self.events = events
        self.fail_close = fail_close
        if self.events is not None:
            self.events.append('presenter-init')

    def close(self) -> None:
        if self.events is not None:
            self.events.append('presenter-close')
        if self.fail_close:
            raise RuntimeError('presenter close failed')


def install_fakes(
        monkeypatch: pytest.MonkeyPatch, events: list[str], *,
        backend: FakeBackend | None = None,
        camera: FakeCamera | None = None) -> tuple[dict[str, Any],
                                                  FakeBackend,
                                                  FakeCamera]:
    provider = SimpleNamespace(
        name='fake',
        is_available=lambda: True,
        unavailable_reason=lambda: '',
        capabilities=SimpleNamespace(presentation=False),
        load_renderer=lambda: None,
        load_presenter=lambda: None,
    )
    backend = backend or FakeBackend(events)
    camera = camera or FakeCamera(events)

    monkeypatch.setattr(
        session_module, 'get_backend', lambda name: provider)
    monkeypatch.setattr(
        session_module, 'create_backend', lambda *args: backend)
    def open_camera(capture_cfg: object) -> tuple[object, int, int, float]:
        events.append('camera-open')
        return camera, 640, 240, 30.0

    monkeypatch.setattr(session_module, 'open_camera', open_camera)
    monkeypatch.setattr(
        session_module, 'OpenCvFrameRenderer',
        lambda backend, viewer_cfg: FakeRenderer(
            backend, viewer_cfg, events))
    monkeypatch.setattr(
        session_module, 'OpenCvPresenter',
        lambda backend, viewer_cfg: FakePresenter(backend, viewer_cfg, events))
    cfg = scenario_config('baseline')
    cfg['video'] = {'output': None}
    cfg['config_tree'] = {'enabled': False}
    return cfg, backend, camera


def test_session_requests_restart_after_config_change(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    events: list[str] = []
    cfg, _, _ = install_fakes(monkeypatch, events)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(cfg), encoding='utf-8')
    session = StereoSession(cfg, 'fake', config_path=path)

    updated = json.loads(json.dumps(cfg))
    updated['pipeline'][1]['disparity']['block_size'] = 5
    path.write_text(json.dumps(updated), encoding='utf-8')
    stamp = time.time_ns() + 1_000_000_000
    os.utime(path, ns=(stamp, stamp))

    try:
        reloaded = session.run()
    finally:
        session.close()

    assert reloaded == updated
    assert 'configuration changed; restarting pipeline' in session.notices


def test_config_tree_edit_is_saved_and_restarts_the_pipeline(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    events: list[str] = []
    cfg, _, _ = install_fakes(monkeypatch, events)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(cfg), encoding='utf-8')
    session = StereoSession(cfg, 'fake', config_path=path)

    updated = json.loads(json.dumps(cfg))
    updated['pipeline'][1]['disparity']['block_size'] = 5

    try:
        assert session._apply_config_edit(updated) is None
        assert json.loads(path.read_text(encoding='utf-8')) == updated
        reloaded = session.run()
    finally:
        session.close()

    assert reloaded == updated
    assert 'configuration changed; restarting pipeline' in session.notices


def test_invalid_config_tree_edit_is_rejected_without_saving(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    events: list[str] = []
    cfg, _, _ = install_fakes(monkeypatch, events)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(cfg), encoding='utf-8')
    session = StereoSession(cfg, 'fake', config_path=path)

    invalid = json.loads(json.dumps(cfg))
    invalid['pipeline'] = invalid['pipeline'][:2]

    try:
        error = session._apply_config_edit(invalid)
    finally:
        session.close()

    assert error is not None
    assert 'invalid configuration' in error
    assert json.loads(path.read_text(encoding='utf-8')) == cfg


def test_config_tree_edit_without_a_config_file_restarts_in_memory(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    cfg, _, _ = install_fakes(monkeypatch, events)
    session = StereoSession(cfg, 'fake')

    updated = json.loads(json.dumps(cfg))
    updated['pipeline'][1]['disparity']['block_size'] = 5

    try:
        assert session._apply_config_edit(updated) is None
        reloaded = session.run()
    finally:
        session.close()

    assert reloaded == updated


def test_invalid_reloaded_config_keeps_the_current_pipeline(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    events: list[str] = []
    camera = FakeCamera(events, interrupt=True)
    cfg, _, _ = install_fakes(monkeypatch, events, camera=camera)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(cfg), encoding='utf-8')
    session = StereoSession(cfg, 'fake', config_path=path)
    original_plan = session.plan

    invalid = json.loads(json.dumps(cfg))
    invalid['pipeline'] = invalid['pipeline'][:2]
    path.write_text(json.dumps(invalid), encoding='utf-8')
    stamp = time.time_ns() + 1_000_000_000
    os.utime(path, ns=(stamp, stamp))

    try:
        with pytest.raises(KeyboardInterrupt):
            session.run()
    finally:
        session.close()

    assert any(
        'configuration reload failed' in notice for notice in session.notices)
    assert session.plan is original_plan


def test_app_run_restarts_with_the_reloaded_config(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple[str, dict[str, Any], str]] = []
    first: dict[str, Any] = {'pipeline': [{'capture': {}}]}
    second: dict[str, Any] = {'pipeline': [{'capture': {}}, {'depth': {}}]}
    updates: list[dict[str, Any] | None] = [second, None]

    class FakeApp:
        def __init__(self, cfg: dict[str, Any], backend_name: str, *,
                     config_path: str | Path | None = None) -> None:
            self.cfg = cfg
            self.backend_name = backend_name
            events.append(('init', cfg, backend_name))

        def run(self) -> dict[str, Any] | None:
            events.append(('run', self.cfg, self.backend_name))
            return updates.pop(0)

        def close(self) -> None:
            events.append(('close', self.cfg, self.backend_name))

    monkeypatch.setattr(app_module, 'StereoApp', FakeApp)
    resolved: list[dict[str, Any]] = []

    def resolve(cfg: dict[str, Any]) -> str:
        resolved.append(cfg)
        return 'reloaded-backend'

    result = app_module.run(
        first, 'initial-backend', config_path='config.json',
        backend_resolver=resolve)

    assert result == 0
    assert resolved == [second]
    assert events == [
        ('init', first, 'initial-backend'),
        ('run', first, 'initial-backend'),
        ('close', first, 'initial-backend'),
        ('init', second, 'reloaded-backend'),
        ('run', second, 'reloaded-backend'),
        ('close', second, 'reloaded-backend'),
    ]


def test_main_wires_config_watching_into_the_app(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = scenario_config('baseline')
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(cfg), encoding='utf-8')
    selected: list[str] = []

    def resolve(_cfg: dict[str, Any], override: str | None) -> str:
        selected.append(str(override))
        return 'fake'

    def fake_run(cfg: dict[str, Any], backend_name: str, *,
                 config_path: str | Path | None = None,
                 backend_resolver: Any = None) -> int:
        assert backend_name == 'fake'
        assert config_path == str(path)
        assert backend_resolver is not None
        assert backend_resolver(cfg) == 'fake'
        return 0

    monkeypatch.setattr(main_module, 'load_config', lambda _path: cfg)
    monkeypatch.setattr(main_module, '_resolve_backend', resolve)
    monkeypatch.setattr(main_module, 'run', fake_run)

    assert main_module.main(
        ['--config', str(path), '--backend', 'override']) == 0
    assert selected == ['override', 'override']


def test_fallback_presentation_is_reported_once(
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    events: list[str] = []
    cfg, _, _ = install_fakes(monkeypatch, events)

    session = StereoSession(cfg, 'fake')
    output = capsys.readouterr().out

    assert len(session.notices) == 1
    assert 'OpenCV fallback' in session.notices[0]
    assert output.count('OpenCV fallback') == 1
    session.close()


def test_normal_close_synchronizes_then_releases_once(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    cfg, _, _ = install_fakes(monkeypatch, events)

    session = StereoSession(cfg, 'fake')
    session.close()
    session.close()

    assert events == [
        'camera-open', 'renderer-init', 'presenter-init', 'synchronize',
        'presenter-close', 'renderer-close', 'backend-close',
        'camera-release']


def test_failing_close_continues_later_cleanup(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    presenter = FakePresenter(None, None, events, fail_close=True)
    cfg, _, _ = install_fakes(monkeypatch, events)
    monkeypatch.setattr(
        session_module, 'OpenCvPresenter', lambda *_args: presenter)
    session = StereoSession(cfg, 'fake')

    with pytest.raises(RuntimeError, match='presenter close failed'):
        session.close()

    assert 'backend-close' in events
    assert 'camera-release' in events


def test_backend_failure_releases_the_camera(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    cfg, _, _ = install_fakes(monkeypatch, events)

    def fail(*_args: object) -> None:
        raise RuntimeError('model load failed')

    monkeypatch.setattr(session_module, 'create_backend', fail)

    with pytest.raises(RuntimeError, match='model load failed'):
        StereoSession(cfg, 'fake')

    assert events == ['camera-open', 'camera-release']


def test_capture_allocation_failure_releases_camera_and_backend(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    backend = FakeBackend(events, fail_capture=True)
    cfg, _, _ = install_fakes(monkeypatch, events, backend=backend)

    with pytest.raises(RuntimeError, match='capture allocation failed'):
        StereoSession(cfg, 'fake')

    assert events == [
        'camera-open', 'backend-close', 'camera-release']


def test_presentation_failure_releases_camera_and_backend(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    cfg, _, _ = install_fakes(monkeypatch, events)

    def fail_presenter(_backend: Any, _viewer_cfg: Any) -> None:
        raise RuntimeError('display creation failed')

    monkeypatch.setattr(
        session_module, 'OpenCvPresenter', fail_presenter)

    with pytest.raises(RuntimeError, match='display creation failed'):
        StereoSession(cfg, 'fake')

    assert events == [
        'camera-open', 'renderer-init', 'renderer-close', 'backend-close',
        'camera-release']


def test_writer_failure_releases_presentation_and_camera(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    cfg, _, _ = install_fakes(monkeypatch, events)
    cfg['video'] = {'output': 'out.mp4', 'fourcc': 'mp4v', 'fps': 30.0}

    def fail_writer(*_args: object) -> None:
        raise RuntimeError('writer failed')

    monkeypatch.setattr(
        session_module, 'open_video_writer', fail_writer)

    with pytest.raises(RuntimeError, match='writer failed'):
        StereoSession(cfg, 'fake')

    assert events == [
        'camera-open', 'renderer-init', 'presenter-init', 'presenter-close',
        'renderer-close', 'backend-close', 'camera-release']


def test_cleanup_failure_does_not_mask_the_original_error(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    camera = FakeCamera(events, fail_release=True)
    cfg, _, _ = install_fakes(monkeypatch, events, camera=camera)

    def fail(*_args: object) -> None:
        raise RuntimeError('model load failed')

    monkeypatch.setattr(session_module, 'create_backend', fail)

    with pytest.raises(RuntimeError, match='model load failed'):
        StereoSession(cfg, 'fake')

    assert events == ['camera-open', 'camera-release']


def test_camera_open_failure_creates_no_other_resources(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    cfg, _, _ = install_fakes(monkeypatch, events)

    def fail_camera(_capture_cfg: object) -> None:
        events.append('camera-open')
        raise RuntimeError('camera unavailable')

    monkeypatch.setattr(session_module, 'open_camera', fail_camera)

    with pytest.raises(RuntimeError, match='camera unavailable'):
        StereoSession(cfg, 'fake')

    assert events == ['camera-open']


def test_geometry_failure_releases_the_camera(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    cfg, _, _ = install_fakes(monkeypatch, events)

    def fail_geometry(*_args: object) -> None:
        raise RuntimeError('geometry failed')

    monkeypatch.setattr(session_module, 'build_geometry', fail_geometry)

    with pytest.raises(RuntimeError, match='geometry failed'):
        StereoSession(cfg, 'fake')

    assert events == ['camera-open', 'camera-release']


def test_renderer_failure_releases_camera_and_backend(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    cfg, _, _ = install_fakes(monkeypatch, events)

    def fail_renderer(_backend: Any, _viewer_cfg: Any) -> None:
        raise RuntimeError('renderer creation failed')

    monkeypatch.setattr(
        session_module, 'OpenCvFrameRenderer', fail_renderer)

    with pytest.raises(RuntimeError, match='renderer creation failed'):
        StereoSession(cfg, 'fake')

    assert events == [
        'camera-open', 'backend-close', 'camera-release']


def test_failing_renderer_close_continues_cleanup(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    cfg, _, _ = install_fakes(monkeypatch, events)
    monkeypatch.setattr(
        session_module, 'OpenCvFrameRenderer',
        lambda backend, viewer_cfg: FakeRenderer(
            backend, viewer_cfg, events, fail_close=True))
    session = StereoSession(cfg, 'fake')

    with pytest.raises(RuntimeError, match='renderer close failed'):
        session.close()

    assert events == [
        'camera-open', 'renderer-init', 'presenter-init', 'synchronize',
        'presenter-close', 'renderer-close', 'backend-close',
        'camera-release']


def test_failing_backend_close_still_releases_the_camera(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    backend = FakeBackend(events, fail_close=True)
    cfg, _, _ = install_fakes(monkeypatch, events, backend=backend)
    session = StereoSession(cfg, 'fake')

    with pytest.raises(RuntimeError, match='backend close failed'):
        session.close()

    assert events == [
        'camera-open', 'renderer-init', 'presenter-init', 'synchronize',
        'presenter-close', 'renderer-close', 'backend-close',
        'camera-release']


def test_normal_close_releases_the_writer_once(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    cfg, _, _ = install_fakes(monkeypatch, events)
    cfg['video'] = {'output': 'out.mp4', 'fourcc': 'mp4v', 'fps': 30.0}

    class FakeWriter:
        def write(self, _frame: object) -> None:
            pass

        def release(self) -> None:
            events.append('writer-release')

    monkeypatch.setattr(
        session_module, 'open_video_writer',
        lambda *_args: FakeWriter())

    session = StereoSession(cfg, 'fake')
    session.close()
    session.close()

    assert events == [
        'camera-open', 'renderer-init', 'presenter-init', 'synchronize',
        'writer-release', 'presenter-close', 'renderer-close',
        'backend-close', 'camera-release']


class ScriptedCapture:
    def __init__(self, frames: list[np.ndarray],
                 events: list[str]) -> None:
        self.frames = frames
        self.events = events

    def read(self) -> tuple[bool, np.ndarray]:
        if not self.frames:
            return False, np.zeros((1, 1), dtype=np.uint8)
        return True, self.frames.pop(0)

    def release(self) -> None:
        self.events.append('camera-release')


class RecordingPresenter:
    supports_config_tree = False

    def __init__(self, _backend: Any, _viewer_cfg: Any,
                 events: list[str]) -> None:
        self.events = events
        self.polls = 0
        self.events.append('presenter-init')

    def present(self, name: str, _frame: object,
                _window_size: tuple[int, int], *,
                interactive: bool = False,
                mouse_callback: Any = None,
                key_callback: Any = None) -> None:
        self.events.append(f'present:{name}')

    def poll_events(self) -> list[InputEvent]:
        self.polls += 1
        if self.polls == 1:
            return [InputEvent(EVENT_ZOOM, value=1.0)]
        return []

    def set_window_title(self, _name: str, _title: str) -> None:
        pass

    def close(self) -> None:
        self.events.append('presenter-close')


def test_app_run_uses_an_arbitrary_backend_for_one_frame_and_cleanup(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    left, right = synthetic_pair()
    side_by_side = np.concatenate((left, right), axis=1)
    raw = np.repeat(side_by_side[:, :, None], 2, axis=2)

    class ArbitraryBackend(OpenCvCpuBackend):
        name = 'arbitrary'

        def close(self) -> None:
            events.append('backend-close')
            super().close()

    provider = SimpleNamespace(
        name='arbitrary',
        is_available=lambda: True,
        unavailable_reason=lambda: '',
        capabilities=SimpleNamespace(presentation=False),
        load_renderer=lambda: None,
        load_presenter=lambda: None,
    )

    def get_backend(name: str) -> SimpleNamespace:
        assert name == 'arbitrary'
        return provider

    def create_backend(name: str, plan: Any, geometry: Any,
                       options: Any) -> ArbitraryBackend:
        assert name == 'arbitrary'
        events.append('backend-create')
        return ArbitraryBackend(plan, geometry, options)

    def open_camera(_capture_cfg: object) -> tuple[Any, int, int, float]:
        events.append('camera-open')
        return (ScriptedCapture([raw], events), CAPTURE_WIDTH,
                FRAME_HEIGHT, 30.0)

    monkeypatch.setattr(session_module, 'get_backend', get_backend)
    monkeypatch.setattr(session_module, 'create_backend', create_backend)
    monkeypatch.setattr(session_module, 'open_camera', open_camera)
    monkeypatch.setattr(
        session_module, 'OpenCvFrameRenderer',
        lambda backend, viewer_cfg: FakeRenderer(backend, viewer_cfg, events))
    monkeypatch.setattr(
        session_module, 'OpenCvPresenter',
        lambda backend, viewer_cfg: RecordingPresenter(
            backend, viewer_cfg, events))

    cfg = scenario_config('baseline')
    cfg['video'] = {'output': None}
    cfg['config_tree'] = {'enabled': False}

    app = StereoApp(cfg, 'arbitrary')
    app.run()
    assert app.controller is not None
    assert app.controller.state.distance < app.controller.initial_distance
    app.close()

    assert events == [
        'camera-open', 'backend-create', 'renderer-init', 'presenter-init',
        'present:depth', 'present:disparity', 'presenter-close',
        'renderer-close', 'backend-close', 'camera-release']


def test_app_run_helper_closes_resources_on_keyboard_interrupt(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    camera = FakeCamera(events, interrupt=True)
    cfg, _, _ = install_fakes(monkeypatch, events, camera=camera)

    with pytest.raises(KeyboardInterrupt):
        run_app(cfg, 'fake')

    assert events.count('camera-release') == 1
    assert events.count('presenter-close') == 1
    assert events.count('renderer-close') == 1
    assert events.count('backend-close') == 1


def test_native_presentation_failure_closes_renderer_and_falls_back(
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    events: list[str] = []

    class NativeRenderer:
        def __init__(self, _backend: Any, _viewer_cfg: Any) -> None:
            events.append('native-renderer-init')

        def close(self) -> None:
            events.append('native-renderer-close')

    def fail_presenter(_backend: Any, _viewer_cfg: Any) -> None:
        raise RuntimeError('native display failed')

    provider = SimpleNamespace(
        name='fake',
        is_available=lambda: True,
        unavailable_reason=lambda: '',
        capabilities=SimpleNamespace(presentation=True),
        resolve_device=lambda _options: None,
        preflight_presentation=lambda _index: True,
        load_renderer=lambda: NativeRenderer,
        load_presenter=lambda: fail_presenter,
    )
    backend = FakeBackend(events)
    camera = FakeCamera(events)
    monkeypatch.setattr(
        session_module, 'get_backend', lambda _name: provider)
    monkeypatch.setattr(
        session_module, 'create_backend', lambda *_args: backend)
    def open_camera(_cfg: object) -> tuple[Any, int, int, float]:
        events.append('camera-open')
        return camera, 640, 240, 30.0

    monkeypatch.setattr(session_module, 'open_camera', open_camera)
    monkeypatch.setattr(
        session_module, 'OpenCvFrameRenderer',
        lambda backend, viewer_cfg: FakeRenderer(
            backend, viewer_cfg, events))
    monkeypatch.setattr(
        session_module, 'OpenCvPresenter',
        lambda backend, viewer_cfg: FakePresenter(
            backend, viewer_cfg, events))
    cfg = scenario_config('baseline')
    cfg['video'] = {'output': None}
    cfg['config_tree'] = {'enabled': False}

    session = StereoSession(cfg, 'fake')
    session.close()

    assert events == [
        'camera-open', 'native-renderer-init', 'native-renderer-close',
        'renderer-init', 'presenter-init', 'synchronize',
        'presenter-close', 'renderer-close', 'backend-close',
        'camera-release']
    assert capsys.readouterr().out.count('OpenCV fallback') == 1


def test_unavailable_native_presentation_falls_back_with_one_notice(
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    events: list[str] = []
    cfg, _, _ = install_fakes(monkeypatch, events)
    provider = SimpleNamespace(
        name='fake',
        is_available=lambda: True,
        unavailable_reason=lambda: '',
        capabilities=SimpleNamespace(presentation=True),
        resolve_device=lambda _options: None,
        preflight_presentation=lambda _index: False,
    )
    monkeypatch.setattr(
        session_module, 'get_backend', lambda _name: provider)

    session = StereoSession(cfg, 'fake')
    output = capsys.readouterr().out

    assert session.native_presentation is False
    assert len(session.notices) == 1
    assert 'fallback' in session.notices[0].lower()
    assert output.count('OpenCV fallback') == 1
    session.close()


def test_native_unsupported_config_tree_is_reported_once(
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    events: list[str] = []

    class NativeRenderer:
        def __init__(self, _backend: Any, _viewer_cfg: Any) -> None:
            pass

        def close(self) -> None:
            pass

    class NativePresenter:
        supports_config_tree = True

        def __init__(self, _backend: Any, _viewer_cfg: Any) -> None:
            pass

        def close(self) -> None:
            pass

    provider = SimpleNamespace(
        name='fake',
        is_available=lambda: True,
        unavailable_reason=lambda: '',
        capabilities=SimpleNamespace(
            presentation=True,
            optional_views=frozenset({'left_window', 'right_window'})),
        resolve_device=lambda _options: None,
        preflight_presentation=lambda _index: True,
        load_renderer=lambda: NativeRenderer,
        load_presenter=lambda: NativePresenter,
    )
    cfg, _, _ = install_fakes(monkeypatch, events)
    cfg['config_tree'] = {'enabled': True}
    monkeypatch.setattr(
        session_module, 'get_backend', lambda _name: provider)

    session = StereoSession(cfg, 'fake')
    output = capsys.readouterr().out

    assert session.native_presentation is True
    assert session.config_tree is None
    assert len(session.notices) == 1
    assert 'config tree' in session.notices[0]
    assert output.count('config tree') == 1
    session.close()


def test_native_fallback_presenter_failure_closes_fallback_renderer(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    class NativeRenderer:
        def __init__(self, _backend: Any, _viewer_cfg: Any) -> None:
            events.append('native-renderer-init')

        def close(self) -> None:
            events.append('native-renderer-close')

    def fail_native_presenter(_backend: Any, _viewer_cfg: Any) -> None:
        raise RuntimeError('native display failed')

    def fail_fallback_presenter(_backend: Any, _viewer_cfg: Any) -> None:
        raise RuntimeError('fallback display failed')

    provider = SimpleNamespace(
        name='fake',
        is_available=lambda: True,
        unavailable_reason=lambda: '',
        capabilities=SimpleNamespace(presentation=True),
        resolve_device=lambda _options: None,
        preflight_presentation=lambda _index: True,
        load_renderer=lambda: NativeRenderer,
        load_presenter=lambda: fail_native_presenter,
    )
    backend = FakeBackend(events)
    camera = FakeCamera(events)
    monkeypatch.setattr(
        session_module, 'get_backend', lambda _name: provider)
    monkeypatch.setattr(
        session_module, 'create_backend', lambda *_args: backend)
    monkeypatch.setattr(
        session_module, 'open_camera',
        lambda _cfg: (camera, 640, 240, 30.0))
    monkeypatch.setattr(
        session_module, 'OpenCvFrameRenderer',
        lambda backend, viewer_cfg: FakeRenderer(
            backend, viewer_cfg, events))
    monkeypatch.setattr(
        session_module, 'OpenCvPresenter', fail_fallback_presenter)
    cfg = scenario_config('baseline')
    cfg['video'] = {'output': None}
    cfg['config_tree'] = {'enabled': False}

    with pytest.raises(RuntimeError, match='fallback display failed'):
        StereoSession(cfg, 'fake')

    assert events == [
        'native-renderer-init', 'native-renderer-close', 'renderer-init',
        'renderer-close', 'backend-close', 'camera-release']
