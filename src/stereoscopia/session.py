"""Application-owned pipeline session lifecycle."""

from __future__ import annotations

from collections import deque
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, cast

from .backends import create_backend, get_backend
from .backends.presentation.base import FrameRenderer, Presenter
from .backends.presentation.opencv import (OpenCvFrameRenderer,
                                            OpenCvPresenter)
from .calibration import build_geometry
from .camera import (OpenCvCameraSource, capture_spec, negotiated_fourcc,
                     open_camera, open_video_writer)
from .config import (compile_backend_options, load_config, pipeline_plan,
                     save_config)
from .config_watch import ConfigWatcher
from .contracts import CaptureSpec
from .output import OutputSink
from .pipeline import Pipeline, disparity_input_size
from .view_controller import ViewController
from .visualization import ConfigTreeViewer

_FALLBACK_VIEWS = frozenset(
    {'left_window', 'right_window', 'config_tree'})


def _resolve_calibration(
        cfg: dict[str, Any], config_path: Path | None = None
) -> dict[str, Any]:
    """Resolve calibration from cfg or from calibration.json next to config."""
    calib = cfg.get('calibration')
    if isinstance(calib, dict):
        return calib
    if config_path is not None:
        calibration_path = config_path.with_name('calibration.json')
        if calibration_path.is_file():
            return load_config(calibration_path)
    raise ValueError(
        'configuration has no calibration section and '
        'calibration.json was not found next to the config file')


class FpsCounter:
    def __init__(self, window: int = 30):
        self.elapsed: deque[float] = deque(maxlen=window)

    def update(self, elapsed: float) -> float:
        if elapsed > 0:
            self.elapsed.append(elapsed)
        if not self.elapsed:
            return 0.0
        return len(self.elapsed) / sum(self.elapsed)


class StereoSession:
    def __init__(self, cfg: dict[str, Any], backend_name: str, *,
                 clock: Callable[[], float] = perf_counter,
                 config_path: str | Path | None = None):
        self.cfg = cfg
        self.backend_name = backend_name
        self.clock = clock
        self.config_path = (
            Path(config_path) if config_path is not None else None)
        self.plan = pipeline_plan(cfg)
        self.capture_options = self.plan.capture_options
        self.video_cfg: dict[str, Any] = cast(
            dict[str, Any], cfg.get('video', {}))
        self.window_size = (int(cfg['display']['width']),
                            int(cfg['display']['height']))
        self.viewer_cfg: dict[str, Any] = cast(
            dict[str, Any], cfg.get('viewer_3d', {}))
        self.fps = FpsCounter()
        self.spec: CaptureSpec | None = None
        self.frame_width = 0
        self.frame_height = 0
        self.pipeline: Pipeline | None = None
        self.camera: OpenCvCameraSource | None = None
        self.renderer: FrameRenderer | None = None
        self.presenter: Presenter | None = None
        self.controller: ViewController | None = None
        self.output: OutputSink | None = None
        self.config_tree: ConfigTreeViewer | None = None
        self.native_presentation = False
        self.optional_views: frozenset[str] = _FALLBACK_VIEWS
        self.notices: list[str] = []
        self._seen_notices: set[str] = set()
        self._config_watcher = (
            ConfigWatcher(self.config_path, self._notify)
            if self.config_path is not None else None)
        self._pending_config: dict[str, Any] | None = None
        self._stack = ExitStack()
        self._closed = False
        _ = self._stack.__enter__()
        try:
            self._initialize()
        except Exception:
            try:
                self._stack.close()
            except Exception:
                pass
            raise

    def _calibration(self) -> dict[str, Any]:
        """Resolve calibration from cfg or from calibration.json next to config."""
        return _resolve_calibration(self.cfg, self.config_path)

    def _initialize(self) -> None:
        provider = get_backend(self.backend_name)
        if not provider.is_available():
            raise RuntimeError(
                f'{self.backend_name} backend unavailable: '
                f'{provider.unavailable_reason()}')

        options = compile_backend_options(self.cfg)
        preflight_options = getattr(provider, 'preflight_options', None)
        if preflight_options is not None:
            preflight_options(self.plan, options)
        native_available = False
        if provider.capabilities.presentation:
            device_index = provider.resolve_device(options)
            native_available = provider.preflight_presentation(device_index)
        capture_cfg = {
            'index': self.capture_options.index,
            'width': self.capture_options.width,
            'height': self.capture_options.height,
            'fps': self.capture_options.fps,
            'fourcc': self.capture_options.fourcc,
        }
        cam, frame_width, frame_height, frame_fps = open_camera(capture_cfg)
        _ = self._stack.callback(cam.release)
        spec = capture_spec(
            self.capture_options, frame_width, frame_height,
            negotiated_format=negotiated_fourcc(
                cam, self.capture_options.fourcc),
            negotiated_fps=frame_fps)
        disparity_width, disparity_height = disparity_input_size(
            self.plan, spec.eye_width, spec.eye_height)
        preflight_capture = getattr(provider, 'preflight_capture', None)
        if preflight_capture is not None:
            preflight_capture(
                self.plan, disparity_width, disparity_height)
        self.spec = spec
        self.frame_width = frame_width
        self.frame_height = frame_height

        geometry = build_geometry(
            self._calibration(), frame_width, frame_height)
        backend = create_backend(
            self.backend_name, self.plan, geometry, options)
        pipeline = Pipeline(self.plan, backend, geometry)
        self.pipeline = pipeline
        _ = self._stack.callback(pipeline.close)

        allocator = getattr(backend, 'capture_host_buffer', None)
        self.camera = OpenCvCameraSource(
            cam, spec, None if allocator is None else allocator, self.clock)

        self._create_presentation(provider, backend, native_available)

        video = self.video_cfg
        writer = None
        if video.get('output'):
            writer = open_video_writer(
                str(video['output']), str(video['fourcc']),
                float(video['fps']), (frame_width, frame_height))
        self.output = OutputSink(self._notify, writer)
        _ = self._stack.callback(self.output.close)

        self.config_tree = None
        presenter = self.presenter
        assert presenter is not None
        tree_cfg = cast(dict[str, Any], self.cfg.get('config_tree', {}))
        if tree_cfg.get('enabled', False):
            if 'config_tree' not in self.optional_views:
                self._notify(
                    'config tree is unavailable with the selected '
                    'presentation; continuing without it')
            elif presenter.supports_config_tree:
                self.config_tree = ConfigTreeViewer(
                    self.cfg, tree_cfg, on_apply=self._apply_config_edit)
            else:
                self._notify(
                    'config tree is unavailable with the selected '
                    'presenter; continuing without it')

        controller = ViewController(self.viewer_cfg)
        controller.primary_window = str(self.plan.depth_options.window)
        controller.enable(controller.primary_window)
        controller.enable(str(self.plan.disparity_options.window))
        for setting, view, label in (
                ('show_left_window', 'left_window', 'left window'),
                ('show_right_window', 'right_window', 'right window')):
            if not video.get(setting, False):
                continue
            if view not in self.optional_views:
                self._notify(
                    f'{label} is unavailable with the selected '
                    'presentation; continuing without it')
                continue
            controller.enable(str(video[view]))
        if self.config_tree is not None:
            controller.enable(str(self.config_tree.window))
        self.controller = controller

        print(f'Backend: {backend.name}')

    def _notify(self, message: str) -> None:
        if message in self._seen_notices:
            return
        self._seen_notices.add(message)
        self.notices.append(message)
        print(message)

    def _validate_config(self, cfg: dict[str, Any]) -> None:
        plan = pipeline_plan(cfg)
        _ = (int(cfg['display']['width']),
             int(cfg['display']['height']))
        _ = compile_backend_options(cfg)
        build_geometry(
            _resolve_calibration(cfg, self.config_path),
            plan.capture_options.width,
            plan.capture_options.height)
        for section in ('video', 'viewer_3d', 'config_tree'):
            if not isinstance(cfg.get(section, {}), dict):
                raise ValueError(f'{section} must be an object')
        tree_cfg = cfg.get('config_tree', {})
        if tree_cfg.get('enabled', False):
            _ = str(tree_cfg['window'])
            width = int(tree_cfg['width'])
            height = int(tree_cfg['height'])
            if width <= 0 or height <= 0:
                raise ValueError(
                    'config_tree width and height must be positive')

    def _apply_config_edit(self, cfg: dict[str, Any]) -> str | None:
        try:
            self._validate_config(cfg)
        except Exception as exc:
            return f'invalid configuration: {exc}'
        if self.config_path is not None:
            try:
                save_config(self.config_path, cfg)
            except OSError as exc:
                return f'could not save {self.config_path}: {exc}'
        self._pending_config = cfg
        return None

    def _configuration_update(self) -> dict[str, Any] | None:
        pending = getattr(self, '_pending_config', None)
        if pending is not None:
            self._pending_config = None
            self._notify('configuration changed; restarting pipeline')
            return pending
        watcher = getattr(self, '_config_watcher', None)
        if watcher is None:
            return None
        cfg = watcher.poll()
        if cfg is None:
            return None
        try:
            self._validate_config(cfg)
        except Exception as exc:
            self._notify(f'configuration reload failed: {exc}')
            return None
        self._notify('configuration changed; restarting pipeline')
        return cfg

    def _create_presentation(self, provider: Any, backend: Any,
                             native_available: bool) -> None:
        renderer_type = None
        presenter_type = None
        if provider.capabilities.presentation and native_available:
            renderer_type = provider.load_renderer()
            presenter_type = provider.load_presenter()
        if renderer_type is not None and presenter_type is not None:
            try:
                renderer = renderer_type(backend, self.viewer_cfg)
                try:
                    presenter = presenter_type(backend, self.viewer_cfg)
                except Exception:
                    renderer.close()
                    raise
            except Exception as exc:
                self._notify(
                    f'native presentation for {provider.name} failed '
                    f'({exc}); using OpenCV fallback')
                renderer, presenter = self._fallback_presentation(backend)
            else:
                self.native_presentation = True
                self.optional_views = provider.capabilities.optional_views
        else:
            if provider.capabilities.presentation:
                message = (f'native presentation for {provider.name} is '
                           'unavailable; using OpenCV fallback')
            else:
                message = (f'{provider.name} has no native presentation; '
                           'using OpenCV fallback')
            self._notify(message)
            renderer, presenter = self._fallback_presentation(backend)
        self.renderer = renderer
        _ = self._stack.callback(renderer.close)
        self.presenter = presenter
        _ = self._stack.callback(presenter.close)

    def _fallback_presentation(
            self, backend: Any) -> tuple[FrameRenderer, Presenter]:
        renderer = OpenCvFrameRenderer(backend, self.viewer_cfg)
        try:
            presenter = OpenCvPresenter(backend, self.viewer_cfg)
        except Exception:
            renderer.close()
            raise
        return renderer, presenter

    def run(self) -> dict[str, Any] | None:
        """Run until quit, or return the new config when a reload is requested."""
        plan = self.plan
        video = self.video_cfg
        disparity_options = plan.disparity_options
        depth_options = plan.depth_options
        pointcloud_mode = depth_options.mode == 'pointcloud'
        assert self.camera is not None
        assert self.pipeline is not None
        assert self.renderer is not None
        assert self.presenter is not None
        assert self.controller is not None
        assert self.output is not None
        camera = self.camera
        pipeline = self.pipeline
        renderer = self.renderer
        presenter = self.presenter
        controller = self.controller
        output = self.output
        depth_name = str(depth_options.window)
        disparity_name = str(disparity_options.window)
        left_name = str(video.get('left_window', 'L'))
        right_name = str(video.get('right_window', 'R'))

        while True:
            update = self._configuration_update()
            if update is not None:
                return update
            frame_start = self.clock()
            captured = camera.read()
            if captured is None:
                break
            output.write_video(captured)

            result = pipeline.run(captured)

            left_display = str(video.get('left_display', 'rgb'))
            right_display = str(video.get('right_display', 'rgb'))
            if controller.is_enabled(left_name):
                image = renderer.render_image(
                    result.left_rect, left_display)
                presenter.present(left_name, image, self.window_size)
            if controller.is_enabled(right_name):
                image = renderer.render_image(
                    result.right_rect, right_display)
                presenter.present(right_name, image, self.window_size)

            if pointcloud_mode:
                if controller.is_enabled(depth_name):
                    image = renderer.render_pointcloud(
                        result, controller.state)
                    if image is not None:
                        presenter.present(
                            depth_name, image, self.window_size,
                            interactive=True)
                    self._update_fps(depth_name, frame_start)
            else:
                if controller.is_enabled(depth_name) and (
                        result.depth is not None):
                    image = renderer.render_depth(
                        result.depth, depth_options, result.color)
                    presenter.present(depth_name, image, self.window_size)
                    self._update_fps(depth_name, frame_start)

            if controller.is_enabled(disparity_name):
                image = renderer.render_disparity(
                    result.disparity, disparity_options.display,
                    result.color)
                presenter.present(
                    disparity_name, image, self.window_size)

            if video.get('left_frame'):
                image = renderer.render_image(
                    result.left_rect, left_display)
                output.save_snapshot(str(video['left_frame']), image)
            if video.get('right_frame'):
                image = renderer.render_image(
                    result.right_rect, right_display)
                output.save_snapshot(str(video['right_frame']), image)

            self._show_config_tree()
            if controller.handle(presenter.poll_events()):
                break

        return None

    def _show_config_tree(self) -> None:
        if self.config_tree is None or self.presenter is None:
            return
        name = str(self.config_tree.window)
        if self.controller is None or not self.controller.is_enabled(name):
            return
        self.presenter.present(
            name, self.config_tree.render(),
            (self.config_tree.width, self.config_tree.height),
            mouse_callback=self.config_tree.on_mouse,
            key_callback=self.config_tree.on_key)

    def _update_fps(self, window: str, frame_start: float) -> None:
        fps = self.fps.update(self.clock() - frame_start)
        assert self.presenter is not None
        self.presenter.set_window_title(window, f'{window} [{fps:.1f} FPS]')

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.pipeline is not None:
                self.pipeline.synchronize()
        finally:
            self._stack.close()
