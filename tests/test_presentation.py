from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import cv2
import numpy as np
import pytest

import stereoscopia.backends.presentation.cuda as cuda_presentation
from stereoscopia.backends import get_backend
from stereoscopia.backends.presentation.base import (EVENT_CLOSE, EVENT_QUIT,
                                                     EVENT_RESET, EVENT_ROTATE,
                                                     EVENT_ZOOM, FrameRenderer,
                                                     Presenter)
from stereoscopia.backends.presentation.cocoa_application import (
    CocoaApplicationOwnership)
from stereoscopia.backends.presentation.cuda import CudaFrameRenderer
from stereoscopia.backends.presentation.metal import MetalFrameRenderer
from stereoscopia.backends.presentation.opencv import (OpenCvFrameRenderer,
                                                       OpenCvPresenter,
                                                       event_for_key)
from stereoscopia.config import pipeline_plan
from stereoscopia.contracts import (Buffer, BufferLayout, BufferRole,
                                    DepthOptions, DisparityFrame,
                                    DisparityOptions, FrameGeometry,
                                    InputEvent, LayoutKind, MetricDepthFrame,
                                    ViewState)
from stereoscopia.session import FpsCounter, StereoSession
from stereoscopia.view_controller import ViewController

from . import fakes
from .synthetic import VIEWER_CONFIG, scenario_config


class FakeBackend:
    def export_host(self, buffer: Any, color_order: str | None = None) -> Any:
        return buffer.data


def test_opencv_adapters_satisfy_presentation_protocols() -> None:
    backend = FakeBackend()
    renderer = OpenCvFrameRenderer(backend, dict(VIEWER_CONFIG))
    presenter = OpenCvPresenter(backend, dict(VIEWER_CONFIG))
    assert isinstance(renderer, FrameRenderer)
    assert isinstance(presenter, Presenter)
    assert presenter.supports_config_tree


def test_native_renderers_satisfy_the_frame_renderer_protocol() -> None:
    backend = FakeBackend()
    for renderer_type in (CudaFrameRenderer, MetalFrameRenderer):
        renderer = renderer_type(backend, dict(VIEWER_CONFIG))
        assert isinstance(renderer, FrameRenderer)


def test_opencv_depth_color_uses_input_image_and_depth_alpha() -> None:
    renderer = OpenCvFrameRenderer(FakeBackend(), dict(VIEWER_CONFIG))
    depth_data = np.array([[0.0, 1.0], [2.0, 4.0]], dtype=np.float32)
    color_data = np.array([
        [[10, 20, 30], [40, 50, 60]],
        [[80, 100, 120], [100, 110, 120]],
    ], dtype=np.uint8)
    depth = MetricDepthFrame(
        Buffer(depth_data, BufferLayout(
            depth_data.shape, 'float32', LayoutKind.HW, 1, 'gray',
            BufferRole.DEPTH, device='cpu')),
        FrameGeometry.identity(2, 2))
    color = Buffer(color_data, BufferLayout(
        color_data.shape, 'uint8', LayoutKind.HWC, 3, 'bgr',
        BufferRole.ALIGNED_COLOR, device='cpu'))

    image = renderer.render_depth(
        depth, DepthOptions(display='color', max_depth=4.0), color)

    expected = np.array([
        [[0, 0, 0], [30, 38, 45]],
        [[40, 50, 60], [0, 0, 0]],
    ], dtype=np.uint8)
    assert np.array_equal(image, expected)


def test_opencv_depth_color_requires_an_input_image() -> None:
    renderer = OpenCvFrameRenderer(FakeBackend(), dict(VIEWER_CONFIG))
    data = np.ones((2, 2), dtype=np.float32)
    depth = MetricDepthFrame(
        Buffer(data, BufferLayout(
            data.shape, 'float32', LayoutKind.HW, 1, 'gray',
            BufferRole.DEPTH, device='cpu')),
        FrameGeometry.identity(2, 2))

    with pytest.raises(ValueError, match='requires an input color image'):
        renderer.render_depth(depth, DepthOptions(display='color'))


def test_opencv_disparity_color_uses_input_image_and_disparity_alpha() -> None:
    renderer = OpenCvFrameRenderer(FakeBackend(), dict(VIEWER_CONFIG))
    disparity_data = np.array([[0.0, 1.0], [2.0, 4.0]], dtype=np.float32)
    color_data = np.array([
        [[10, 20, 30], [40, 60, 80]],
        [[80, 100, 120], [100, 110, 120]],
    ], dtype=np.uint8)
    disparity = DisparityFrame(
        Buffer(disparity_data, BufferLayout(
            disparity_data.shape, 'float32', LayoutKind.HW, 1, 'gray',
            BufferRole.DISPARITY, device='cpu')),
        FrameGeometry.identity(2, 2))
    color = Buffer(color_data, BufferLayout(
        color_data.shape, 'uint8', LayoutKind.HWC, 3, 'bgr',
        BufferRole.ALIGNED_COLOR, device='cpu'))

    image = renderer.render_disparity(
        disparity, DisparityOptions(display='color').display, color)

    expected = np.array([
        [[0, 0, 0], [0, 0, 0]],
        [[27, 33, 40], [100, 110, 120]],
    ], dtype=np.uint8)
    assert np.array_equal(image, expected)


def test_opencv_disparity_color_requires_an_input_image() -> None:
    renderer = OpenCvFrameRenderer(FakeBackend(), dict(VIEWER_CONFIG))
    data = np.ones((2, 2), dtype=np.float32)
    disparity = DisparityFrame(
        Buffer(data, BufferLayout(
            data.shape, 'float32', LayoutKind.HW, 1, 'gray',
            BufferRole.DISPARITY, device='cpu')),
        FrameGeometry.identity(2, 2))

    with pytest.raises(ValueError, match='requires an input color image'):
        renderer.render_disparity(disparity, 'color')


def test_cuda_renderer_uses_native_point_cloud_rendering() -> None:
    calls: list[tuple[Any, ViewState, Any]] = []

    class NativeBackend:
        def render_pointcloud(self, frame: Any, viewer: Any) -> str:
            calls.append((frame, viewer.state, viewer.source))
            return 'native-cloud'

        def export_host(self, *args: Any, **kwargs: Any) -> Any:
            pytest.fail('CUDA point-cloud rendering must not export to host')

    renderer = CudaFrameRenderer(NativeBackend(), dict(VIEWER_CONFIG))
    result = SimpleNamespace(points=object(), color=object())
    state = ViewState(distance=2.0)

    assert renderer.render_pointcloud(cast(Any, result), state) == (
        'native-cloud')
    assert calls == [(result.points, state, result.color)]


def test_native_renderers_forward_depth_color_to_the_backend() -> None:
    calls: list[tuple[object, float, str, object]] = []

    class NativeBackend:
        def render_depth(self, depth: object, max_depth: float, mode: str,
                         roi: object = None, color: object = None) -> str:
            calls.append((depth, max_depth, mode, color))
            return 'native-depth'

    depth = object()
    color = object()
    options = DepthOptions(display='color', max_depth=4.0)
    for renderer_type in (CudaFrameRenderer, MetalFrameRenderer):
        renderer = renderer_type(NativeBackend(), dict(VIEWER_CONFIG))
        image = renderer.render_depth(
            cast(Any, depth), options, cast(Any, color))
        assert image == 'native-depth'

    assert calls == [
        (depth, 4.0, 'color', color),
        (depth, 4.0, 'color', color),
    ]


def test_native_renderers_forward_disparity_color_to_the_backend() -> None:
    calls: list[tuple[object, str, object]] = []

    class NativeBackend:
        def render_disparity(self, disparity: object, mode: str,
                             roi: object = None, color: object = None) -> str:
            calls.append((disparity, mode, color))
            return 'native-disparity'

    disparity = object()
    color = object()
    for renderer_type in (CudaFrameRenderer, MetalFrameRenderer):
        renderer = renderer_type(NativeBackend(), dict(VIEWER_CONFIG))
        image = renderer.render_disparity(
            cast(Any, disparity), 'color', cast(Any, color))
        assert image == 'native-disparity'

    assert calls == [
        (disparity, 'color', color),
        (disparity, 'color', color),
    ]


def test_cuda_presenter_presents_native_buffers_on_the_display(
        monkeypatch: pytest.MonkeyPatch) -> None:
    presented: list[tuple[str, Any]] = []
    host_calls: list[str] = []

    class FakeDisplay:
        def __init__(self, *args: Any) -> None:
            pass

        def present(self, name: str, image: Any) -> None:
            presented.append((name, image))

        def poll_events(self) -> list[InputEvent]:
            return []

        def set_window_title(self, name: str, title: str) -> None:
            pass

        def close(self) -> None:
            pass

    class HostRecorder:
        def present(self, name: str, *args: Any, **kwargs: Any) -> None:
            host_calls.append(name)

    monkeypatch.setattr(
        cuda_presentation, 'CudaOpenGLDisplay', FakeDisplay)
    backend = SimpleNamespace(device=SimpleNamespace(index=0))
    presenter = cuda_presentation.CudaPresenter(backend, dict(VIEWER_CONFIG))
    presenter.host = cast(Any, HostRecorder())
    frame = Buffer(
        np.zeros((4, 4, 3), dtype=np.uint8),
        BufferLayout((4, 4, 3), 'uint8', LayoutKind.HWC, 3, 'rgb',
                     BufferRole.DISPLAY, device='cuda'))

    presenter.present('depth', frame, (4, 4))

    assert presented == [('depth', frame.data)]
    assert host_calls == []


def test_cocoa_application_is_initialized_once_for_all_displays() -> None:
    shared_calls: list[str] = []
    policies: list[object] = []
    launches: list[str] = []

    app = SimpleNamespace(
        setActivationPolicy_=policies.append,
        finishLaunching=lambda: launches.append('launch'))

    def shared_application() -> SimpleNamespace:
        shared_calls.append('shared')
        return app

    cocoa = SimpleNamespace(
        NSApplicationActivationPolicyRegular='regular',
        NSApplication=SimpleNamespace(sharedApplication=shared_application))
    owner = CocoaApplicationOwnership()

    first = owner.acquire(cocoa)
    second = owner.acquire(cocoa)

    assert first is app
    assert second is app
    assert shared_calls == ['shared']
    assert policies == ['regular']
    assert launches == ['launch']
    assert owner.users == 2

    owner.release()
    assert owner.users == 1
    owner.release()
    assert owner.users == 0
    owner.release()
    assert owner.users == 0

    assert owner.acquire(cocoa) is app
    assert shared_calls == ['shared']
    assert policies == ['regular']
    assert launches == ['launch']


def test_opencv_presenter_closes_only_windows_it_opened(
        monkeypatch: pytest.MonkeyPatch) -> None:
    destroyed: list[str] = []
    monkeypatch.setattr(cv2, 'destroyWindow', destroyed.append)
    monkeypatch.setattr(cv2, 'destroyAllWindows', lambda: pytest.fail(
        'presenter must not tear down the global OpenCV registry'))
    presenter = OpenCvPresenter(FakeBackend(), dict(VIEWER_CONFIG))
    presenter._opened.update(('left', 'depth'))

    presenter.close()

    assert sorted(destroyed) == ['depth', 'left']
    assert not presenter._opened


def test_opencv_presenter_reopens_a_closed_window_name(
        monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []
    destroyed: list[str] = []
    monkeypatch.setattr(
        cv2, 'namedWindow', lambda name, _flags: opened.append(name))
    monkeypatch.setattr(cv2, 'resizeWindow', lambda *_args: None)
    monkeypatch.setattr(cv2, 'imshow', lambda *_args: None)
    monkeypatch.setattr(cv2, 'waitKey', lambda _delay: 255)
    monkeypatch.setattr(cv2, 'getWindowProperty', lambda *_args: 0)
    monkeypatch.setattr(cv2, 'destroyWindow', destroyed.append)

    presenter = OpenCvPresenter(FakeBackend(), dict(VIEWER_CONFIG))
    presenter.present('L', object(), (10, 10))
    assert presenter.poll_events() == [InputEvent(EVENT_CLOSE, name='L')]
    assert not presenter._opened

    presenter.present('L', object(), (10, 10))
    assert opened == ['L', 'L']
    assert presenter._opened == {'L'}

    presenter.close()
    assert destroyed == ['L']


def test_native_providers_resolve_renderers_and_presenters() -> None:
    for name in ('metal', 'pytorch_cuda', 'pytorch_s2m2'):
        provider = get_backend(name)
        assert provider.load_renderer() is not None
        assert provider.load_presenter() is not None


def test_cuda_presenter_requests_the_compute_device(
        monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Any, ...]] = []

    class FakeDisplay:
        def __init__(self, *args: Any) -> None:
            calls.append(args)

    monkeypatch.setattr(
        cuda_presentation, 'CudaOpenGLDisplay', FakeDisplay)
    backend = SimpleNamespace(device=SimpleNamespace(index=1))

    presenter = cuda_presentation.CudaPresenter(backend, dict(VIEWER_CONFIG))

    assert calls == [(1280, 720, 1)]
    assert presenter.supports_config_tree is False


def test_cuda_presenter_preflights_the_compute_device(
        monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int | None] = []

    class FakeDisplay:
        @classmethod
        def probe_device(cls, index: int | None) -> bool:
            calls.append(index)
            return True

    monkeypatch.setattr(
        cuda_presentation, 'CudaOpenGLDisplay', FakeDisplay)

    assert cuda_presentation.CudaPresenter.preflight_device(2)
    assert calls == [2]


def test_cuda_provider_forwards_presentation_preflight(
        monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int | None] = []

    def preflight(cls: Any, index: int | None) -> bool:
        calls.append(index)
        return True

    monkeypatch.setattr(
        cuda_presentation.CudaPresenter, 'preflight_device',
        classmethod(preflight))

    assert get_backend('pytorch_cuda').preflight_presentation(2)
    assert calls == [2]


def test_key_events_are_normalized() -> None:
    assert event_for_key(ord('q')) == InputEvent(EVENT_QUIT)
    assert event_for_key(27) == InputEvent(EVENT_QUIT)
    assert event_for_key(ord('r')) == InputEvent(EVENT_RESET)
    assert event_for_key(ord('+')) == InputEvent(EVENT_ZOOM, value=1.0)
    assert event_for_key(ord('-')) == InputEvent(EVENT_ZOOM, value=-1.0)
    assert event_for_key(ord('x')) is None


def test_opencv_presenter_routes_keys_to_consuming_callbacks(
        monkeypatch: pytest.MonkeyPatch) -> None:
    keys = iter([ord('x'), ord('q')])
    monkeypatch.setattr(cv2, 'namedWindow', lambda *_args: None)
    monkeypatch.setattr(cv2, 'resizeWindow', lambda *_args: None)
    monkeypatch.setattr(cv2, 'imshow', lambda *_args: None)
    monkeypatch.setattr(cv2, 'waitKey', lambda _delay: next(keys))
    monkeypatch.setattr(cv2, 'getWindowProperty', lambda *_args: 1)
    presenter = OpenCvPresenter(FakeBackend(), dict(VIEWER_CONFIG))
    seen: list[int] = []

    def callback(key: int) -> bool:
        seen.append(key)
        return key == ord('x')

    presenter.present('tree', object(), (10, 10), key_callback=callback)

    assert presenter.poll_events() == []
    assert presenter.poll_events() == [InputEvent(EVENT_QUIT)]
    assert seen == [ord('x'), ord('q')]


def test_view_controller_applies_events_and_window_policy() -> None:
    controller = ViewController(dict(VIEWER_CONFIG))
    controller.primary_window = 'depth'
    controller.enable('depth')
    controller.enable('left')

    assert not controller.handle([
        InputEvent(EVENT_ROTATE, 'yaw', 10.0),
        InputEvent(EVENT_ROTATE, 'pitch', 5.0),
        InputEvent(EVENT_ZOOM, value=1.0),
    ])
    assert controller.state.yaw == pytest.approx(
        10.0 * VIEWER_CONFIG['rotate_speed'])
    assert controller.state.pitch == pytest.approx(
        5.0 * VIEWER_CONFIG['rotate_speed'])
    assert controller.state.distance < VIEWER_CONFIG['camera_distance']

    assert not controller.handle([InputEvent(EVENT_RESET)])
    assert controller.state.yaw == 0.0
    assert controller.state.pitch == 0.0
    assert controller.state.distance == pytest.approx(
        VIEWER_CONFIG['camera_distance'])

    assert not controller.handle([InputEvent(EVENT_CLOSE, name='left')])
    assert not controller.is_enabled('left')
    assert controller.is_enabled('depth')

    assert controller.handle([InputEvent(EVENT_CLOSE, name='depth')])
    assert not controller.is_enabled('depth')


def test_view_controller_quits_on_quit_event() -> None:
    controller = ViewController(dict(VIEWER_CONFIG))
    assert controller.handle([InputEvent(EVENT_QUIT)])
    assert controller.quit_requested


class FakeCamera:
    def __init__(self, frames: int) -> None:
        self.frames = frames

    def read(self) -> object | None:
        if self.frames == 0:
            return None
        self.frames -= 1
        return object()


def fake_result() -> SimpleNamespace:
    return SimpleNamespace(
        left='raw-left', right='raw-right',
        left_rect='rect-left', right_rect='rect-right',
        color='aligned-color', disparity=object(), depth=object(), points=None)


class FakePipeline:
    def run(self, captured: object) -> SimpleNamespace:
        return fake_result()


class FakeRenderer:
    def __init__(self) -> None:
        self.image_buffers: list[tuple[object, str]] = []
        self.depth_colors: list[object] = []
        self.disparity_colors: list[object] = []

    def render_image(self, buffer: object, mode: str) -> str:
        self.image_buffers.append((buffer, mode))
        return f'image:{buffer}'

    def render_disparity(self, disparity: object, mode: str,
                         color: object = None) -> str:
        self.disparity_colors.append(color)
        return 'disparity'

    def render_depth(self, depth: object, options: object,
                     color: object = None) -> str:
        self.depth_colors.append(color)
        return 'depth'

    def render_pointcloud(self, result: object, state: object) -> str:
        return 'cloud'

    def close(self) -> None:
        pass


class FakePresenter:
    supports_config_tree = True

    def __init__(self, batches: list[list[InputEvent]]) -> None:
        self.batches = batches
        self.presented: list[str] = []

    def present(self, name: str, frame: object,
                window_size: tuple[int, int], *,
                interactive: bool = False,
                mouse_callback: Any = None,
                key_callback: Any = None) -> None:
        self.presented.append(name)

    def poll_events(self) -> list[InputEvent]:
        return self.batches.pop(0) if self.batches else []

    def set_window_title(self, name: str, title: str) -> None:
        pass

    def close(self) -> None:
        pass


class RecordingOutputSink:
    def __init__(self) -> None:
        self.snapshots: list[tuple[str, object]] = []
        self.videos: list[object] = []

    def write_video(self, captured: object) -> None:
        self.videos.append(captured)

    def save_snapshot(self, path: str, frame: object) -> None:
        self.snapshots.append((path, frame))

    def close(self) -> None:
        pass


def run_session(controller: ViewController, presenter: FakePresenter,
                *, frames: int = 2,
                video: dict[str, Any] | None = None,
                output: RecordingOutputSink | None = None) -> FakeRenderer:
    cfg = scenario_config('baseline')
    plan = pipeline_plan(cfg)
    session = StereoSession.__new__(StereoSession)
    session.plan = plan
    session.video_cfg = video or {
        'output': None,
        'left_window': 'L',
        'right_window': 'R',
        'show_left_window': False,
        'show_right_window': False,
    }
    session.window_size = (640, 240)
    session.camera = cast(Any, FakeCamera(frames))
    session.pipeline = cast(Any, FakePipeline())
    renderer = FakeRenderer()
    session.renderer = renderer
    session.presenter = presenter
    session.controller = controller
    session.fps = FpsCounter()
    session.clock = fakes.FakeClock(step=0.01)
    session.output = cast(Any, output or RecordingOutputSink())
    session.config_tree = None
    session.run()
    return renderer


def test_session_passes_aligned_color_to_depth_renderer() -> None:
    controller = ViewController(dict(VIEWER_CONFIG))
    controller.primary_window = 'depth'
    controller.enable('depth')
    presenter = FakePresenter([[]])

    renderer = run_session(controller, presenter, frames=1)

    assert renderer.depth_colors == ['aligned-color']


def test_session_passes_aligned_color_to_disparity_renderer() -> None:
    controller = ViewController(dict(VIEWER_CONFIG))
    controller.primary_window = 'disparity'
    controller.enable('disparity')
    presenter = FakePresenter([[]])

    renderer = run_session(controller, presenter, frames=1)

    assert renderer.disparity_colors == ['aligned-color']


def test_run_disables_closed_auxiliary_window() -> None:
    controller = ViewController(dict(VIEWER_CONFIG))
    controller.primary_window = 'depth'
    controller.enable('depth')
    controller.enable('L')
    controller.enable('disparity')
    presenter = FakePresenter([[
        InputEvent(EVENT_CLOSE, name='L')], []])

    run_session(controller, presenter)

    assert presenter.presented == [
        'L', 'depth', 'disparity', 'depth', 'disparity']
    assert not controller.is_enabled('L')
    assert not controller.quit_requested


def test_camera_windows_and_snapshots_use_rectified_eyes() -> None:
    controller = ViewController(dict(VIEWER_CONFIG))
    controller.primary_window = 'depth'
    for name in ('L', 'R', 'depth', 'disparity'):
        controller.enable(name)
    presenter = FakePresenter([[]])
    output = RecordingOutputSink()

    renderer = run_session(controller, presenter, frames=1, video={
        'output': None,
        'left_window': 'L',
        'right_window': 'R',
        'show_left_window': True,
        'show_right_window': True,
        'left_frame': 'left.png',
        'right_frame': 'right.png',
    }, output=output)

    assert renderer.image_buffers == [
        ('rect-left', 'rgb'),
        ('rect-right', 'rgb'),
        ('rect-left', 'rgb'),
        ('rect-right', 'rgb'),
    ]
    assert output.snapshots == [
        ('left.png', 'image:rect-left'),
        ('right.png', 'image:rect-right'),
    ]


def test_run_quits_when_primary_window_closes() -> None:
    controller = ViewController(dict(VIEWER_CONFIG))
    controller.primary_window = 'depth'
    controller.enable('depth')
    controller.enable('disparity')
    presenter = FakePresenter([[
        InputEvent(EVENT_CLOSE, name='depth')]])

    run_session(controller, presenter)

    assert presenter.presented == ['depth', 'disparity']
    assert controller.quit_requested
