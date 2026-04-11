from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from stereoscopia.backends import create_backend, get_backend
from stereoscopia.backends.capture import capture_buffer
from stereoscopia.backends.presentation.cuda import CudaFrameRenderer
from stereoscopia.backends.pytorch_s2m2 import (_CHECKPOINT_NAME,
                                                _DEFAULT_CACHE)
from stereoscopia.calibration import StereoGeometry, build_geometry
from stereoscopia.config import compile_backend_options, pipeline_plan
from stereoscopia.contracts import (Buffer, BufferRole, CaptureSpec,
                                    DisparityFrame, FrameGeometry,
                                    MetricDepthFrame, PointCloudFrame,
                                    RoiOptions, ViewState)
from stereoscopia.pipeline import Pipeline

from .runtime import capture_spec, stereo_pair
from .ssim import structural_similarity
from .synthetic import (CAPTURE_WIDTH, DISTORTED_CALIBRATION,
                        FLAT_WALL_DISPARITY, FRAME_HEIGHT, FRAME_WIDTH,
                        NUM_DISPARITIES,
                        RECTIFY_GROUNDTRUTH, SCENARIOS, VIEWER_CONFIG,
                        flat_wall_pair, groundtruth_dir, load_saved_frames,
                        scenario_config)

pytestmark = pytest.mark.hardware

ACCELERATORS = ('metal', 'opencv_gpu', 'pytorch_cuda', 'pytorch_s2m2')
S2M2_CHECKPOINT_ENV = 'STEREOSCOPIA_S2M2_CHECKPOINT'

MIN_IMAGE_SSIM = 0.90
MIN_DISPARITY_SSIM = 0.50
MIN_VALID_DISPARITY_SSIM = 0.90
MIN_VALID_OVERLAP = 0.40
MIN_RECTIFY_SSIM = 0.97
SCENARIO_MIN_DISPARITY_SSIM = {
    'baseline': MIN_DISPARITY_SSIM,
    'downsample_upsample': 0.25,
    'effects': 0.25,
}


def accelerator_config(name: str,
                       scenario: str = 'baseline') -> dict[str, Any]:
    cfg = scenario_config(scenario)
    cfg['backend'] = {'name': name}
    return cfg


def ensure_local_s2m2_checkpoint(cfg: dict[str, Any]) -> Path:
    backend = cfg.setdefault('backend', {})
    if not isinstance(backend, dict):
        pytest.fail('S2M2 test config must use a backend object')
    options = backend.setdefault('pytorch_s2m2', {})
    if not isinstance(options, dict):
        pytest.fail('S2M2 test config must use a pytorch_s2m2 object')
    configured = str(options.get('checkpoint', ''))
    if configured:
        path = Path(configured).expanduser()
        if not path.is_file():
            pytest.fail(f'S2M2 checkpoint does not exist: {path}')
        return path
    env_path = os.environ.get(S2M2_CHECKPOINT_ENV)
    if env_path:
        path = Path(env_path).expanduser()
        if not path.is_file():
            pytest.fail(
                f'{S2M2_CHECKPOINT_ENV} does not point to a file: {path}')
        options['checkpoint'] = str(path)
        return path
    cached = _DEFAULT_CACHE / _CHECKPOINT_NAME
    if not cached.is_file():
        pytest.skip(
            'S2M2 checkpoint unavailable; pre-fetch it or set '
            f'{S2M2_CHECKPOINT_ENV}')
    options['checkpoint'] = str(cached)
    return cached


def create_accelerator(name: str, cfg: dict[str, Any],
                       geometry: StereoGeometry | None = None,
                       plan: Any = None) -> Any:
    if name == 'pytorch_s2m2':
        ensure_local_s2m2_checkpoint(cfg)
    provider = get_backend(name)
    if not provider.is_available():
        pytest.skip(f'{name} unavailable: {provider.unavailable_reason()}')
    plan = plan or pipeline_plan(cfg)
    if geometry is None:
        geometry = build_geometry(
            cfg['calibration'], CAPTURE_WIDTH, FRAME_HEIGHT)
    return create_backend(
        name, plan, geometry, compile_backend_options(cfg))


def identity_geometry(width: int, height: int) -> StereoGeometry:
    rows, columns = np.mgrid[0:height, 0:width]
    map_x = columns.astype(np.float32)
    map_y = rows.astype(np.float32)
    return StereoGeometry(
        map_x.copy(), map_y.copy(), map_x.copy(), map_y.copy(),
        np.eye(4), 300.0, 0.06)


def export(backend: Any, value: Any) -> np.ndarray:
    if isinstance(value, DisparityFrame):
        value = value.data
    if isinstance(value, Buffer):
        array = backend.export_host(value)
    elif isinstance(value, np.ndarray):
        array = value
    else:
        array = value.detach().cpu().numpy()
    array = np.asarray(array)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    return np.ascontiguousarray(array)


def run_pipeline(backend: Any, cfg: dict[str, Any], geometry: Any,
                 left: np.ndarray, right: np.ndarray) -> Any:
    pipeline = Pipeline(pipeline_plan(cfg), backend, geometry)
    return pipeline.run(stereo_pair(left, right))


@pytest.mark.parametrize('scenario', SCENARIOS)
@pytest.mark.parametrize('name', ACCELERATORS)
def test_accelerator_matches_cpu_reference_with_ssim(
        name: str, scenario: str) -> None:
    left, right = load_saved_frames()
    cfg = accelerator_config(name, scenario)
    geometry = build_geometry(
        cfg['calibration'], CAPTURE_WIDTH, FRAME_HEIGHT)
    backend = create_accelerator(name, cfg, geometry)
    try:
        result = run_pipeline(backend, cfg, geometry, left, right)
        actual_left = export(backend, result.left_rect)
        actual_disparity = export(backend, result.disparity)
    finally:
        backend.close()

    output = groundtruth_dir(scenario)
    expected_left = np.load(output / 'left_rect.npy')
    expected_disparity = np.load(output / 'disparity.npy')

    assert actual_left.shape == expected_left.shape
    assert actual_disparity.shape == expected_disparity.shape
    assert structural_similarity(
        expected_left, actual_left, 255.0) >= MIN_IMAGE_SSIM

    disparity_range = float(NUM_DISPARITIES)
    assert structural_similarity(
        expected_disparity, actual_disparity,
        disparity_range) >= SCENARIO_MIN_DISPARITY_SSIM[scenario]

    valid = (expected_disparity > 0) & (actual_disparity > 0)
    assert valid.mean() >= MIN_VALID_OVERLAP
    masked_expected = np.where(valid, expected_disparity, 0.0)
    masked_actual = np.where(valid, actual_disparity, 0.0)
    assert structural_similarity(
        masked_expected, masked_actual, disparity_range,
        mask=valid) >= MIN_VALID_DISPARITY_SSIM


def match_pair(backend: Any, cfg: dict[str, Any], geometry: Any,
               left: np.ndarray, right: np.ndarray) -> np.ndarray:
    pair = backend.import_pair(stereo_pair(left, right))
    pair = backend.rectify(pair)
    disparity = backend.match(pair, pipeline_plan(cfg).disparity_options)
    return export(backend, disparity)


@pytest.mark.parametrize('name', ACCELERATORS)
def test_accelerator_disparity_handles_partial_threadgroups(name: str) -> None:
    left, right = load_saved_frames()
    width, height = 305, 231
    left = left[:height, :width].copy()
    right = right[:height, :width].copy()
    cfg = accelerator_config(name)
    geometry = identity_geometry(width, height)
    plan = pipeline_plan(cfg)
    cpu = create_backend(
        'opencv_cpu', plan, geometry, compile_backend_options(cfg))
    expected = match_pair(cpu, cfg, geometry, left, right)
    backend = create_accelerator(name, cfg, geometry, plan)
    try:
        actual = match_pair(backend, cfg, geometry, left, right)
    finally:
        backend.close()

    assert actual.shape == expected.shape
    assert np.any(actual > 0)
    disparity_range = float(NUM_DISPARITIES)
    assert structural_similarity(
        expected, actual, disparity_range) >= MIN_DISPARITY_SSIM

    valid = (expected > 0) & (actual > 0)
    assert valid.mean() >= MIN_VALID_OVERLAP
    masked_expected = np.where(valid, expected, 0.0)
    masked_actual = np.where(valid, actual, 0.0)
    assert structural_similarity(
        masked_expected, masked_actual, disparity_range,
        mask=valid) >= MIN_VALID_DISPARITY_SSIM


def test_metal_depth_preview_stays_on_device(monkeypatch: Any) -> None:
    cfg = accelerator_config('metal')
    backend = create_accelerator('metal', cfg)
    try:
        data = np.array([
            [2.0, 4.0, 6.0, 8.0],
            [10.0, 12.0, 14.0, 16.0],
            [18.0, 20.0, 22.0, 0.0],
        ], dtype=np.float32)
        input_validity = np.isfinite(data) & (data > 0)
        input_validity[0, 1] = False
        disparity = DisparityFrame(
            Buffer.host(data, BufferRole.DISPARITY),
            FrameGeometry.identity(data.shape[1], data.shape[0]),
            Buffer.host(input_validity, BufferRole.VALIDITY))
        exports: list[BufferRole] = []
        original_export = backend.export_host

        def recording_export(buffer: Buffer,
                             color_order: str | None = None) -> Any:
            exports.append(buffer.layout.role)
            return original_export(buffer, color_order)

        monkeypatch.setattr(backend, 'export_host', recording_export)
        depth = backend.metric_depth(disparity, backend.geometry)
        display = backend.render_depth(depth, 5.0, 'grayscale')

        assert exports == []
        assert depth.data.layout.device == 'metal'
        assert depth.validity is not None
        assert depth.validity.layout.device == 'metal'
        assert display.layout.device == 'metal'

        depth_data = original_export(depth.data)
        valid = original_export(depth.validity).astype(bool)
        q_matrix = disparity.effective_q(backend.geometry.Q)
        rows, columns = np.mgrid[0:data.shape[0], 0:data.shape[1]]
        numerator = (q_matrix[2, 0] * columns +
                     q_matrix[2, 1] * rows +
                     q_matrix[2, 2] * data + q_matrix[2, 3])
        denominator = (q_matrix[3, 0] * columns +
                       q_matrix[3, 1] * rows +
                       q_matrix[3, 2] * data + q_matrix[3, 3])
        with np.errstate(divide='ignore', invalid='ignore'):
            expected = numerator / denominator
        expected_valid = (input_validity & np.isfinite(data) & (data > 0) &
                          np.isfinite(expected) & (expected > 0))
        assert np.array_equal(valid, expected_valid)
        assert depth_data[0, 1] == 0.0
        assert np.allclose(depth_data[valid], expected[valid], rtol=1e-4,
                           atol=1e-4)
    finally:
        backend.close()


def test_metal_depth_render_normalizes_metric_depth() -> None:
    cfg = accelerator_config('metal')
    backend = create_accelerator('metal', cfg)
    try:
        data = np.array([[0.0, 1.0], [2.0, 5.0]], dtype=np.float32)
        frame = MetricDepthFrame(
            Buffer.host(data, BufferRole.DEPTH),
            FrameGeometry.identity(2, 2),
            Buffer.host(data > 0, BufferRole.VALIDITY))
        display = export(
            backend, backend.render_depth(frame, 4.0, 'grayscale'))
        expected = np.array([[0, 191], [127, 0]], dtype=np.uint8)
        assert np.array_equal(display, np.repeat(expected[..., None], 3,
                                                 axis=2))
    finally:
        backend.close()


def test_metal_depth_render_color_uses_input_image() -> None:
    cfg = accelerator_config('metal')
    backend = create_accelerator('metal', cfg)
    try:
        data = np.array([[0.0, 2.0], [2.0, 4.0]], dtype=np.float32)
        frame = MetricDepthFrame(
            Buffer.host(data, BufferRole.DEPTH),
            FrameGeometry.identity(2, 2),
            Buffer.host(data > 0, BufferRole.VALIDITY))
        colors = np.array([
            [[10, 20, 30], [40, 60, 80]],
            [[80, 100, 120], [100, 110, 120]],
        ], dtype=np.uint8)
        color = Buffer.host(colors, BufferRole.ALIGNED_COLOR, 'bgr')
        display = export(
            backend, backend.render_depth(frame, 4.0, 'color', color=color))
        expected = np.array([
            [[0, 0, 0], [20, 30, 40]],
            [[40, 50, 60], [0, 0, 0]],
        ], dtype=np.uint8)
        assert np.array_equal(display, expected)
    finally:
        backend.close()


def test_cuda_depth_render_color_uses_input_image() -> None:
    cfg = accelerator_config('pytorch_cuda')
    backend = create_accelerator('pytorch_cuda', cfg)
    try:
        data = np.array([[0.0, 2.0], [2.0, 4.0]], dtype=np.float32)
        frame = MetricDepthFrame(
            Buffer.host(data, BufferRole.DEPTH),
            FrameGeometry.identity(2, 2),
            Buffer.host(data > 0, BufferRole.VALIDITY))
        colors = np.array([
            [[10, 20, 30], [40, 60, 80]],
            [[80, 100, 120], [100, 110, 120]],
        ], dtype=np.uint8)
        color = Buffer.host(colors, BufferRole.ALIGNED_COLOR, 'bgr')
        display = export(
            backend, backend.render_depth(frame, 4.0, 'color', color=color))
        expected = np.array([
            [[0, 0, 0], [20, 30, 40]],
            [[40, 50, 60], [0, 0, 0]],
        ], dtype=np.uint8)
        assert np.array_equal(display, expected)
    finally:
        backend.close()


def test_metal_disparity_render_color_uses_input_image() -> None:
    cfg = accelerator_config('metal')
    backend = create_accelerator('metal', cfg)
    try:
        data = np.array([[0.0, 16.0], [32.0, 64.0]], dtype=np.float32)
        frame = DisparityFrame(
            Buffer.host(data, BufferRole.DISPARITY),
            FrameGeometry.identity(2, 2),
            Buffer.host(data > 0, BufferRole.VALIDITY))
        colors = np.array([
            [[10, 20, 30], [40, 60, 80]],
            [[80, 100, 120], [100, 110, 120]],
        ], dtype=np.uint8)
        color = Buffer.host(colors, BufferRole.ALIGNED_COLOR, 'bgr')
        display = export(
            backend, backend.render_disparity(frame, 'color', color=color))
        expected = np.array([
            [[0, 0, 0], [10, 15, 20]],
            [[40, 50, 60], [100, 110, 120]],
        ], dtype=np.uint8)
        assert np.array_equal(display, expected)
    finally:
        backend.close()


def test_cuda_disparity_render_color_uses_input_image() -> None:
    cfg = accelerator_config('pytorch_cuda')
    backend = create_accelerator('pytorch_cuda', cfg)
    try:
        data = np.array([[0.0, 16.0], [32.0, 64.0]], dtype=np.float32)
        frame = DisparityFrame(
            Buffer.host(data, BufferRole.DISPARITY),
            FrameGeometry.identity(2, 2),
            Buffer.host(data > 0, BufferRole.VALIDITY))
        colors = np.array([
            [[10, 20, 30], [40, 60, 80]],
            [[80, 100, 120], [100, 110, 120]],
        ], dtype=np.uint8)
        color = Buffer.host(colors, BufferRole.ALIGNED_COLOR, 'bgr')
        display = export(
            backend, backend.render_disparity(frame, 'color', color=color))
        expected = np.array([
            [[0, 0, 0], [0, 0, 0]],
            [[27, 33, 40], [100, 110, 120]],
        ], dtype=np.uint8)
        assert np.array_equal(display, expected)
    finally:
        backend.close()


def test_cuda_pointcloud_preview_stays_on_device(
        monkeypatch: Any) -> None:
    cfg = accelerator_config('pytorch_cuda')
    backend = create_accelerator('pytorch_cuda', cfg)
    try:
        points = np.zeros((8, 8, 3), dtype=np.float32)
        points[2, 2] = (0.0, 0.0, 0.5)
        points[4, 4] = (0.0, 0.0, 2.0)
        points[6, 4] = (0.5, -0.5, 2.0)
        colors = np.full((8, 8, 3), (1, 2, 3), dtype=np.uint8)
        colors[2, 2] = (40, 50, 60)
        colors[4, 4] = (70, 80, 90)
        colors[6, 4] = (100, 110, 120)
        frame = PointCloudFrame(
            Buffer.host(points, BufferRole.POINTS, 'xyz'),
            FrameGeometry.identity(8, 8),
            Buffer.host(np.ones((8, 8), dtype=bool), BufferRole.VALIDITY))
        result = cast(Any, SimpleNamespace(
            points=frame,
            color=Buffer.host(
                colors, BufferRole.ALIGNED_COLOR, 'bgr')))
        viewer_cfg = dict(
            VIEWER_CONFIG, stride=2, point_size=1, max_depth=5.0,
            background=[10, 20, 30])
        renderer = CudaFrameRenderer(backend, viewer_cfg)
        exports: list[BufferRole] = []
        original_export = backend.export_host

        def recording_export(buffer: Buffer,
                             color_order: str | None = None) -> Any:
            exports.append(buffer.layout.role)
            return original_export(buffer, color_order)

        monkeypatch.setattr(backend, 'export_host', recording_export)
        display = renderer.render_pointcloud(
            result, ViewState(distance=1.0))

        assert exports == []
        assert display is not None
        assert display.layout.device == 'cuda'
        assert display.layout.role is BufferRole.DISPLAY
        assert display.layout.channel_order == 'rgb'
        assert tuple(display.data.shape) == (8, 8, 3)

        expected = np.empty((8, 8, 3), dtype=np.uint8)
        expected[:, :] = (30, 20, 10)
        expected[4, 4] = (60, 50, 40)
        expected[3, 5] = (120, 110, 100)
        assert np.array_equal(original_export(display), expected)
    finally:
        backend.close()


def test_metal_capture_array_matches_upload_path() -> None:
    left, right = load_saved_frames()
    frame = np.hstack((left, right))
    cfg = accelerator_config('metal')
    backend = create_accelerator('metal', cfg)
    spec = capture_spec(CAPTURE_WIDTH, FRAME_HEIGHT)
    try:
        capture = backend.capture_host_buffer(spec)
        assert capture is not None
        np.copyto(capture, frame)
        captured = capture_buffer(capture, spec)

        def process(source: Any) -> tuple[np.ndarray, np.ndarray]:
            pair = backend.import_capture(source)
            rectified = backend.rectify(pair)
            disparity = backend.match(
                rectified, pipeline_plan(cfg).disparity_options)
            return export(backend, rectified.left), export(backend, disparity)

        expected_left, expected_disparity = process(captured)
        copied = capture_buffer(np.array(frame, copy=True), spec)
        actual_left, actual_disparity = process(copied)
        assert np.array_equal(expected_left, actual_left)
        assert np.array_equal(expected_disparity, actual_disparity)
    finally:
        backend.close()


def test_metal_yuyv_capture_decodes_on_device(monkeypatch: Any) -> None:
    left, right = load_saved_frames()
    luma = np.hstack((left, right))
    height, width = luma.shape
    yuyv = np.empty((height, width, 2), dtype=np.uint8)
    yuyv[:, :, 0] = luma
    yuyv[:, :, 1] = 128
    cfg = accelerator_config('metal')
    backend = create_accelerator('metal', cfg)
    spec = CaptureSpec(
        width=width, height=height, fps=30.0, fourcc='YUYV',
        layout='side-by-side', eye_width=width // 2,
        eye_height=height, channels=2)
    try:
        capture = backend.capture_host_buffer(spec)
        assert capture is not None
        np.copyto(capture, yuyv)
        captured = capture_buffer(capture, spec)
        exports: list[BufferRole] = []
        original_export = backend.export_host

        def recording_export(buffer: Buffer,
                             color_order: str | None = None) -> Any:
            exports.append(buffer.layout.role)
            return original_export(buffer, color_order)

        monkeypatch.setattr(backend, 'export_host', recording_export)
        pair = backend.import_capture(captured)
        rectified = backend.rectify(pair)
        assert exports == []
        assert rectified.left.layout.device == 'metal'
        actual = original_export(rectified.left)

        gray_spec = CaptureSpec(
            width=width, height=height, fps=30.0, fourcc='YUYV',
            layout='side-by-side', eye_width=width // 2,
            eye_height=height, channels=1)
        reference = backend.rectify(
            backend.import_capture(capture_buffer(luma.copy(), gray_spec)))
        expected = original_export(reference.left)
        assert np.array_equal(actual, expected)
    finally:
        backend.close()


def test_metal_point_cloud_roi_stays_on_device(monkeypatch: Any) -> None:
    cfg = accelerator_config('metal')
    backend = create_accelerator('metal', cfg)
    try:
        data = np.array([
            [2.0, 4.0, 6.0, 0.0],
            [8.0, 10.0, 12.0, 14.0],
            [16.0, 18.0, 20.0, 22.0],
        ], dtype=np.float32)
        disparity = DisparityFrame(
            Buffer.host(data, BufferRole.DISPARITY),
            FrameGeometry.identity(4, 3),
            Buffer.host(data > 0, BufferRole.VALIDITY))
        points = backend.reproject(disparity, backend.geometry)
        exports: list[BufferRole] = []
        original_export = backend.export_host

        def recording_export(buffer: Buffer,
                             color_order: str | None = None) -> Any:
            exports.append(buffer.layout.role)
            return original_export(buffer, color_order)

        monkeypatch.setattr(backend, 'export_host', recording_export)
        minimum = (-0.1, -0.1, 0.0)
        maximum = (0.1, 0.1, 2.0)
        filtered = backend.filter_points(
            points, RoiOptions(enabled=True, min=minimum, max=maximum))
        assert exports == []
        assert filtered.validity is not None
        assert filtered.validity.layout.device == 'metal'

        valid = original_export(filtered.validity).astype(bool)
        exported = original_export(filtered.data)
        expected = (
            original_export(points.validity).astype(bool) &
            np.isfinite(exported).all(axis=2) &
            (exported >= np.asarray(minimum, dtype=np.float32)).all(axis=2) &
            (exported <= np.asarray(maximum, dtype=np.float32)).all(axis=2))
        assert np.array_equal(valid, expected)
    finally:
        backend.close()


def test_metal_disparity_spans_multiple_threadgroup_chunks() -> None:
    left, right = load_saved_frames()
    width, height = 313, 229
    left = left[:height, :width].copy()
    right = right[:height, :width].copy()
    cfg = accelerator_config('metal')
    for stage in cfg['pipeline']:
        if 'disparity' in stage:
            stage['disparity'].update(
                min_disparity=0, num_disparities=80, block_size=7)
    geometry = identity_geometry(width, height)
    plan = pipeline_plan(cfg)
    cpu = create_backend(
        'opencv_cpu', plan, geometry, compile_backend_options(cfg))
    expected = match_pair(cpu, cfg, geometry, left, right)
    backend = create_accelerator('metal', cfg, geometry, plan)
    try:
        actual = match_pair(backend, cfg, geometry, left, right)
    finally:
        backend.close()

    disparity_range = 80.0
    assert np.any(actual > 0)
    assert actual.max() < disparity_range
    assert structural_similarity(
        expected, actual, disparity_range) >= MIN_DISPARITY_SSIM

    valid = (expected > 0) & (actual > 0)
    assert valid.mean() >= MIN_VALID_OVERLAP
    masked_expected = np.where(valid, expected, 0.0)
    masked_actual = np.where(valid, actual, 0.0)
    assert structural_similarity(
        masked_expected, masked_actual, disparity_range,
        mask=valid) >= MIN_VALID_DISPARITY_SSIM


def test_metal_flat_wall_matching_ignores_photometric_gradient() -> None:
    left, right = flat_wall_pair()
    cfg = accelerator_config('metal')
    for stage in cfg['pipeline']:
        if 'disparity' in stage:
            stage['disparity'].update(
                num_disparities=160, block_size=21, uniqueness_ratio=1,
                luma_prefilter='dog')
    geometry = build_geometry(
        cfg['calibration'], CAPTURE_WIDTH, FRAME_HEIGHT)
    plan = pipeline_plan(cfg)
    backend = create_accelerator('metal', cfg, geometry, plan)
    try:
        pair = backend.rectify(backend.import_pair(stereo_pair(left, right)))
        disparity = backend.match(pair, plan.disparity_options)
        points = backend.reproject(disparity, geometry)
        data = export(backend, disparity)
        valid = export(backend, disparity.validity).astype(bool)
        clouds = export(backend, points.data)
        cloud_valid = export(backend, points.validity).astype(bool)
    finally:
        backend.close()

    z = clouds[..., 2]
    rows, columns = np.mgrid[0:FRAME_HEIGHT, 0:FRAME_WIDTH]
    window = (
        (columns >= FLAT_WALL_DISPARITY + 10) &
        (columns < FRAME_WIDTH - 10) &
        (rows >= 20) & (rows < FRAME_HEIGHT - 20))
    mask = (valid & cloud_valid & np.isfinite(clouds).all(axis=2) &
            (z > 0.05) & (z < 2.0) & window)
    assert mask.sum() > 0.2 * FRAME_WIDTH * FRAME_HEIGHT
    assert abs(float(np.median(data[mask])) - FLAT_WALL_DISPARITY) < 3.0
    design = np.column_stack((
        np.ones(int(mask.sum())), columns[mask], rows[mask]))
    coefficients = np.linalg.lstsq(design, z[mask], rcond=None)[0]
    residual = (z[mask] - design @ coefficients) * 1000.0
    assert np.sqrt(np.mean(residual ** 2)) < 10.0


@pytest.mark.parametrize('name', ACCELERATORS)
def test_accelerator_rectification_matches_cpu_with_ssim(name: str) -> None:
    left, right = load_saved_frames()
    cfg = scenario_config(
        'baseline', calibration=DISTORTED_CALIBRATION)
    cfg['backend'] = {'name': name}
    backend = create_accelerator(name, cfg)
    try:
        pair = backend.import_pair(stereo_pair(left, right))
        rectified = backend.rectify(pair)
        actual_left = export(backend, rectified.left)
        actual_right = export(backend, rectified.right)
    finally:
        backend.close()

    output = groundtruth_dir(RECTIFY_GROUNDTRUTH)
    expected_left = np.load(output / 'left_rect.npy')
    expected_right = np.load(output / 'right_rect.npy')

    assert actual_left.shape == expected_left.shape
    assert actual_right.shape == expected_right.shape
    assert structural_similarity(
        expected_left, actual_left, 255.0) >= MIN_RECTIFY_SSIM
    assert structural_similarity(
        expected_right, actual_right, 255.0) >= MIN_RECTIFY_SSIM
