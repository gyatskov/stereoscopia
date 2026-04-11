from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Literal, cast

import cv2
import numpy as np
import pytest

from stereoscopia.backends import create_backend, get_backend
from stereoscopia.backends.base import ComputeBackend
from stereoscopia.backends.cpu_ops import (TemporalFilter,
                                           median_blur as cpu_median_blur,
                                           morph_close as cpu_morph_close)
from stereoscopia.backends.filtering import ellipse_footprint
from stereoscopia.backends.torch_ops import TorchTemporalFilter
from stereoscopia.calibration import build_geometry
from stereoscopia.config import compile_backend_options, pipeline_plan
from stereoscopia.contracts import (Buffer, BufferRole, DisparityFrame,
                                    DisparityOptions, FrameGeometry,
                                    LayoutKind, MedianBlurOptions,
                                    MorphCloseOptions, PipelinePlan,
                                    RoiOptions, StereoGeometry,
                                    TemporalOptions)
from stereoscopia.pipeline import Pipeline, resize_dimensions

from .runtime import stereo_pair
from .synthetic import scenario_config, synthetic_pair

BACKENDS = ('opencv_cpu', 'metal', 'opencv_gpu', 'pytorch_cuda')
ROOT = Path(__file__).resolve().parents[1]
SHIPPED_CONFIGS = ('config.json', 'config.cuda.json')
WIDTH = 4
HEIGHT = 3
FOCAL = 300.0
BASELINE = 0.06


@dataclass
class BackendCase:
    name: str
    backend: Any
    geometry: StereoGeometry


def standard_q(offset: float = 0.0) -> np.ndarray:
    return np.array([
        [1.0, 0.0, 0.0, -1.5],
        [0.0, 1.0, 0.0, -1.0],
        [0.0, 0.0, 0.0, FOCAL],
        [0.0, 0.0, 1.0 / BASELINE, offset],
    ], dtype=np.float64)


def skewed_q() -> np.ndarray:
    return np.array([
        [1.0, 0.0, 0.0, -1.5],
        [0.0, 1.0, 0.0, -1.0],
        [0.01, -0.02, 0.0, FOCAL],
        [-0.001, 0.002, 1.0 / BASELINE, 20.0],
    ], dtype=np.float64)


def centered_q(width: int, height: int) -> np.ndarray:
    q = standard_q()
    q[0, 3] = -(width - 1) / 2.0
    q[1, 3] = -(height - 1) / 2.0
    return q


def make_geometry(q: np.ndarray | None = None,
                  width: int = WIDTH,
                  height: int = HEIGHT) -> StereoGeometry:
    rows, columns = np.mgrid[0:height, 0:width]
    map_x = columns.astype(np.float32)
    map_y = rows.astype(np.float32)
    return StereoGeometry(
        map_x.copy(), map_y.copy(), map_x.copy(), map_y.copy(),
        standard_q() if q is None else q, FOCAL, BASELINE)


def shipped_geometry(config_name: str,
                     zero_disparity: bool) -> StereoGeometry:
    cfg = json.loads((ROOT / config_name).read_text(encoding='utf-8'))
    capture = next(iter(cfg['pipeline'][0].values()))
    config_path = ROOT / config_name
    calibration_path = config_path.with_name('calibration.json')
    if calibration_path.is_file():
        calibration = dict(json.loads(calibration_path.read_text(encoding='utf-8')))
    else:
        calibration = dict(cfg['calibration'])
    calibration['zero_disparity'] = zero_disparity
    return build_geometry(
        calibration, int(capture['width']), int(capture['height']))


def make_disparity(
        data: Any, geometry: FrameGeometry | None = None,
        validity: Any = None) -> DisparityFrame:
    data = np.asarray(data, dtype=np.float32)
    frame_geometry = geometry or FrameGeometry.identity(WIDTH, HEIGHT)
    if validity is None:
        validity = np.isfinite(data) & (data > 0)
    return DisparityFrame(
        Buffer.host(data, BufferRole.DISPARITY), frame_geometry,
        Buffer.host(np.asarray(validity, dtype=bool), BufferRole.VALIDITY))


def backend_marks(name: str) -> Any:
    return () if name == 'opencv_cpu' else pytest.mark.hardware


@pytest.fixture(params=[
    pytest.param(name, id=name, marks=backend_marks(name))
    for name in BACKENDS
])
def backend_case(request: pytest.FixtureRequest) -> Iterator[BackendCase]:
    name = cast(str, request.param)
    provider = get_backend(name)
    if not provider.is_available():
        pytest.skip(f'{name} unavailable: {provider.unavailable_reason()}')
    cfg = scenario_config('baseline')
    cfg['backend'] = {'name': name}
    geometry = make_geometry()
    backend = create_backend(
        name, pipeline_plan(cfg), geometry, compile_backend_options(cfg))
    try:
        yield BackendCase(name, backend, geometry)
    finally:
        backend.close()


@pytest.fixture(params=[
    pytest.param(
        (backend, width, height), id=f'{backend}-{width}x{height}',
        marks=backend_marks(backend))
    for backend in BACKENDS
    for width, height in ((305, 231), (313, 229))
])
def sized_backend_case(
        request: pytest.FixtureRequest) -> Iterator[BackendCase]:
    name, width, height = cast(tuple[str, int, int], request.param)
    provider = get_backend(name)
    if not provider.is_available():
        pytest.skip(f'{name} unavailable: {provider.unavailable_reason()}')
    cfg = scenario_config('baseline')
    cfg['backend'] = {'name': name}
    geometry = make_geometry(centered_q(width, height), width, height)
    backend = create_backend(
        name, pipeline_plan(cfg), geometry, compile_backend_options(cfg))
    try:
        yield BackendCase(name, backend, geometry)
    finally:
        backend.close()


def test_point_export_is_canonical_hwc3(backend_case: BackendCase) -> None:
    data = np.array([
        [2.0, 4.0, 6.0, 0.0],
        [8.0, 10.0, 12.0, 14.0],
        [16.0, 18.0, 20.0, 22.0],
    ], dtype=np.float32)
    frame = make_disparity(data)
    points = backend_case.backend.reproject(frame, backend_case.geometry)

    layout = points.data.layout
    assert layout.shape == (HEIGHT, WIDTH, 3)
    assert layout.channels == 3
    assert layout.channel_order == 'xyz'
    if layout.storage_shape is not None:
        assert layout.storage_shape[:2] == (HEIGHT, WIDTH)
        assert layout.storage_shape[2] >= layout.channels

    exported = backend_case.backend.export_host(points.data)
    assert exported.shape == (HEIGHT, WIDTH, 3)
    assert exported.dtype == np.float32
    assert exported.flags['C_CONTIGUOUS']

    valid = backend_case.backend.export_host(
        points.validity).astype(bool)
    assert valid.shape == (HEIGHT, WIDTH)
    assert valid.any()
    assert np.isfinite(exported[valid]).all()

    rows, columns = np.mgrid[0:HEIGHT, 0:WIDTH]
    with np.errstate(divide='ignore', invalid='ignore'):
        expected = np.stack((
            (columns - 1.5) * BASELINE / data,
            (rows - 1.0) * BASELINE / data,
            FOCAL * BASELINE / data,
        ), axis=2)
    assert np.allclose(
        exported[valid], expected[valid], rtol=1e-4, atol=1e-4)


def test_point_cloud_roi_updates_validity_without_changing_points(
        backend_case: BackendCase) -> None:
    data = np.array([
        [2.0, 4.0, 6.0, 0.0],
        [8.0, 10.0, 12.0, 14.0],
        [16.0, 18.0, 20.0, 22.0],
    ], dtype=np.float32)
    points = backend_case.backend.reproject(
        make_disparity(data), backend_case.geometry)
    before = backend_case.backend.export_host(points.data)
    original = backend_case.backend.export_host(
        points.validity).astype(bool)

    minimum = (-0.1, -0.1, 0.0)
    maximum = (0.1, 0.1, 2.0)
    filtered = backend_case.backend.filter_points(
        points, RoiOptions(enabled=True, min=minimum, max=maximum))
    after = backend_case.backend.export_host(filtered.data)
    valid = backend_case.backend.export_host(
        filtered.validity).astype(bool)

    expected = (
        original & np.isfinite(after).all(axis=2) &
        (after >= np.asarray(minimum, dtype=np.float32)).all(axis=2) &
        (after <= np.asarray(maximum, dtype=np.float32)).all(axis=2))
    assert np.array_equal(after, before)
    assert np.array_equal(valid, expected)


def test_match_validity_matches_data_rule(
        backend_case: BackendCase) -> None:
    left, right = synthetic_pair()
    disparity = backend_case.backend.match(
        stereo_pair(left, right), DisparityOptions())
    data = backend_case.backend.export_host(disparity.data)
    valid = backend_case.backend.export_host(
        disparity.validity).astype(bool)

    assert valid.any()
    assert np.array_equal(valid, np.isfinite(data) & (data > 0))


def test_metric_depth_validity_agrees_with_data(
        backend_case: BackendCase) -> None:
    data = np.array([
        [2.0, 0.0, 6.0, 8.0],
        [10.0, np.nan, 14.0, 16.0],
        [18.0, 20.0, np.inf, -4.0],
    ], dtype=np.float32)
    stale = np.ones((HEIGHT, WIDTH), dtype=bool)
    depth = backend_case.backend.metric_depth(
        make_disparity(data, validity=stale), backend_case.geometry)
    values = backend_case.backend.export_host(depth.data)
    valid = backend_case.backend.export_host(depth.validity).astype(bool)
    expected = np.isfinite(data) & (data > 0)

    assert np.array_equal(valid, expected)
    assert np.isfinite(values[valid]).all()
    assert (values[valid] > 0).all()
    assert np.array_equal(values[~valid], np.zeros_like(values[~valid]))


def test_reproject_validity_requires_finite_points(
        backend_case: BackendCase) -> None:
    q = standard_q()
    q[3] = [0.0, 0.0, 1.0, -2.0]
    geometry = make_geometry(q)
    data = np.full((HEIGHT, WIDTH), 2.0, dtype=np.float32)

    points = backend_case.backend.reproject(make_disparity(data), geometry)
    values = backend_case.backend.export_host(points.data)
    valid = backend_case.backend.export_host(points.validity).astype(bool)

    assert not valid.any()
    assert not np.isfinite(values).all()


def test_metric_depth_matches_reprojected_z_for_full_q(
        backend_case: BackendCase) -> None:
    geometry = make_geometry(skewed_q())
    data = np.array([
        [2.0, 4.0, 6.0, 8.0],
        [10.0, 12.0, 14.0, 16.0],
        [18.0, 20.0, 22.0, 24.0],
    ], dtype=np.float32)
    frame = make_disparity(data)

    depth = backend_case.backend.metric_depth(frame, geometry)
    points = backend_case.backend.reproject(frame, geometry)
    depth_data = backend_case.backend.export_host(depth.data)
    point_data = backend_case.backend.export_host(points.data)
    valid = (
        backend_case.backend.export_host(depth.validity).astype(bool) &
        backend_case.backend.export_host(points.validity).astype(bool))

    assert valid.any()
    assert np.allclose(
        depth_data[valid], point_data[..., 2][valid],
        rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize('config_name', SHIPPED_CONFIGS)
@pytest.mark.parametrize(
    'zero_disparity', (True, False), ids=('zero', 'nonzero'))
def test_metric_depth_matches_reprojected_z_for_shipped_calibration(
        backend_case: BackendCase, config_name: str,
        zero_disparity: bool) -> None:
    geometry = shipped_geometry(config_name, zero_disparity)
    if not zero_disparity:
        assert geometry.Q[3, 3] != 0.0
    data = np.array([
        [2.0, 4.0, 6.0, 8.0],
        [10.0, 12.0, 14.0, 16.0],
        [18.0, 20.0, 22.0, 24.0],
    ], dtype=np.float32)
    frame = make_disparity(data)

    depth = backend_case.backend.metric_depth(frame, geometry)
    points = backend_case.backend.reproject(frame, geometry)
    depth_data = backend_case.backend.export_host(depth.data)
    point_data = backend_case.backend.export_host(points.data)
    valid = (
        backend_case.backend.export_host(depth.validity).astype(bool) &
        backend_case.backend.export_host(points.validity).astype(bool))

    assert valid.any()
    assert np.allclose(
        depth_data[valid], point_data[..., 2][valid],
        rtol=1e-4, atol=1e-4)


def test_zero_disparity_metric_depth_is_fb_over_d(
        backend_case: BackendCase) -> None:
    data = np.array([
        [2.0, 3.0, 4.0, 5.0],
        [6.0, 8.0, 10.0, 12.0],
        [15.0, 20.0, 24.0, 30.0],
    ], dtype=np.float32)
    depth = backend_case.backend.metric_depth(
        make_disparity(data), backend_case.geometry)
    exported = backend_case.backend.export_host(depth.data)
    assert np.allclose(
        exported, FOCAL * BASELINE / data, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('config_name', SHIPPED_CONFIGS)
def test_shipped_zero_disparity_metric_depth_is_fb_over_d(
        backend_case: BackendCase, config_name: str) -> None:
    geometry = shipped_geometry(config_name, True)
    data = np.array([
        [2.0, 3.0, 4.0, 5.0],
        [6.0, 8.0, 10.0, 12.0],
        [15.0, 20.0, 24.0, 30.0],
    ], dtype=np.float32)
    depth = backend_case.backend.metric_depth(
        make_disparity(data), geometry)
    exported = backend_case.backend.export_host(depth.data)
    expected = geometry.focal_length_px * geometry.baseline_m / data
    assert np.allclose(exported, expected, rtol=1e-5, atol=1e-5)


def test_temporal_median_averages_middle_values_and_ignores_invalid() -> None:
    options = TemporalOptions(enabled=True, method='median', window=5)
    filter_ = TemporalFilter(options, (2, 2))
    first = filter_.apply(np.array(
        [[2.0, 0.0], [4.0, np.nan]], dtype=np.float32))
    second = filter_.apply(np.array(
        [[6.0, 8.0], [np.inf, 3.0]], dtype=np.float32))

    assert np.allclose(first, [[2.0, 0.0], [4.0, 0.0]])
    assert np.allclose(second, [[4.0, 8.0], [4.0, 3.0]])

    empty = TemporalFilter(options, (1, 2))
    result = empty.apply(np.array(
        [[0.0, np.nan]], dtype=np.float32))
    assert np.array_equal(result, [[0.0, 0.0]])


def test_torch_temporal_median_matches_cpu_reference() -> None:
    torch = pytest.importorskip('torch')
    options = {
        'enabled': True, 'method': 'median', 'alpha': 0.5, 'window': 5}
    filter_ = TorchTemporalFilter(options, torch)
    first_geometry = FrameGeometry.identity(2, 2)
    shifted = np.eye(4)
    shifted[0, 3] = 1.0
    second_geometry = FrameGeometry(2, 2, shifted)

    first = filter_.apply(
        torch.tensor([[2.0, 0.0], [4.0, float('nan')]]),
        first_geometry.signature)
    second = filter_.apply(
        torch.tensor([[6.0, 8.0], [float('inf'), 3.0]]),
        first_geometry.signature)
    reset = filter_.apply(
        torch.tensor([[10.0, 10.0], [10.0, 10.0]]),
        second_geometry.signature)
    restored = filter_.apply(
        torch.tensor([[6.0, 6.0], [6.0, 6.0]]),
        first_geometry.signature)

    assert torch.allclose(
        first, torch.tensor([[2.0, 0.0], [4.0, 0.0]]))
    assert torch.allclose(
        second, torch.tensor([[4.0, 8.0], [4.0, 3.0]]))
    assert torch.allclose(reset, torch.full((2, 2), 10.0))
    assert torch.allclose(restored, torch.full((2, 2), 6.0))


def test_temporal_median_matches_cpu_reference(
        backend_case: BackendCase) -> None:
    options = TemporalOptions(enabled=True, method='median', window=5)
    geometry = FrameGeometry.identity(2, 2)
    backend = backend_case.backend
    first = backend.temporal('temporal:semantics', make_disparity(
        np.array([[2.0, 0.0], [4.0, np.nan]], dtype=np.float32),
        geometry), options)
    second = backend.temporal('temporal:semantics', make_disparity(
        np.array([[6.0, 8.0], [np.inf, 3.0]], dtype=np.float32),
        geometry), options)

    assert np.allclose(
        backend.export_host(first.data), [[2.0, 0.0], [4.0, 0.0]])
    assert np.allclose(
        backend.export_host(second.data), [[4.0, 8.0], [4.0, 3.0]])

    empty = backend.temporal('temporal:empty', make_disparity(
        np.array([[0.0, np.nan]], dtype=np.float32),
        FrameGeometry.identity(2, 1)), options)
    assert np.array_equal(
        backend.export_host(empty.data), [[0.0, 0.0]])


def test_temporal_history_resets_after_returning_to_old_geometry(
        backend_case: BackendCase) -> None:
    options = TemporalOptions(enabled=True, method='median', window=5)
    backend = backend_case.backend
    first_geometry = FrameGeometry.identity(2, 2)
    shifted = np.eye(4)
    shifted[0, 3] = 1.0
    second_geometry = FrameGeometry(2, 2, shifted)

    backend.temporal('temporal:geometry', make_disparity(
        np.full((2, 2), 2.0, dtype=np.float32), first_geometry), options)
    backend.temporal('temporal:geometry', make_disparity(
        np.full((2, 2), 10.0, dtype=np.float32), second_geometry), options)
    result = backend.temporal('temporal:geometry', make_disparity(
        np.full((2, 2), 6.0, dtype=np.float32), first_geometry), options)
    assert np.allclose(backend.export_host(result.data), 6.0)


def test_temporal_options_change_resets_history(
        backend_case: BackendCase) -> None:
    backend = backend_case.backend
    geometry = FrameGeometry.identity(2, 2)
    backend.temporal(
        'temporal:options', make_disparity(
            np.full((2, 2), 2.0, dtype=np.float32), geometry),
        TemporalOptions(enabled=True, method='median', window=5))
    result = backend.temporal(
        'temporal:options', make_disparity(
            np.full((2, 2), 6.0, dtype=np.float32), geometry),
        TemporalOptions(enabled=True, method='median', window=2))
    assert np.allclose(backend.export_host(result.data), 6.0)


def test_temporal_history_resets_on_geometry_change(
        backend_case: BackendCase) -> None:
    options = TemporalOptions(enabled=True, method='median', window=5)
    first = make_disparity(np.full((HEIGHT, WIDTH), 2.0, dtype=np.float32))
    transform = np.eye(4)
    transform[0, 3] = 1.0
    shifted = FrameGeometry(WIDTH, HEIGHT, transform)
    second = make_disparity(
        np.full((HEIGHT, WIDTH), 6.0, dtype=np.float32), shifted)

    backend_case.backend.temporal('temporal:0', first, options)
    result = backend_case.backend.temporal('temporal:0', second, options)
    exported = backend_case.backend.export_host(result.data)
    assert np.allclose(exported, 6.0)


def test_temporal_stage_histories_are_independent(
        backend_case: BackendCase) -> None:
    options = TemporalOptions(enabled=True, method='median', window=5)
    backend = backend_case.backend

    backend.temporal('temporal:0', make_disparity(
        np.full((HEIGHT, WIDTH), 2.0, dtype=np.float32)), options)
    backend.temporal('temporal:1', make_disparity(
        np.full((HEIGHT, WIDTH), 10.0, dtype=np.float32)), options)
    first_stage = backend.temporal('temporal:0', make_disparity(
        np.full((HEIGHT, WIDTH), 6.0, dtype=np.float32)), options)
    second_stage = backend.temporal('temporal:1', make_disparity(
        np.full((HEIGHT, WIDTH), 14.0, dtype=np.float32)), options)

    assert np.allclose(backend.export_host(first_stage.data), 4.0)
    assert np.allclose(backend.export_host(second_stage.data), 12.0)


def test_backend_reset_clears_temporal_history(
        backend_case: BackendCase) -> None:
    options = TemporalOptions(enabled=True, method='median', window=5)
    backend = backend_case.backend
    backend.temporal('temporal:0', make_disparity(
        np.full((HEIGHT, WIDTH), 2.0, dtype=np.float32)), options)
    backend.temporal('temporal:0', make_disparity(
        np.full((HEIGHT, WIDTH), 6.0, dtype=np.float32)), options)
    backend.reset()
    result = backend.temporal('temporal:0', make_disparity(
        np.full((HEIGHT, WIDTH), 5.0, dtype=np.float32)), options)
    assert np.allclose(backend.export_host(result.data), 5.0)


def test_temporal_ema_ignores_non_finite_observations(
        backend_case: BackendCase) -> None:
    options = TemporalOptions(enabled=True, method='ema', alpha=0.5)
    backend = backend_case.backend
    first = make_disparity(np.full((HEIGHT, WIDTH), 4.0, dtype=np.float32))
    second_data = np.full((HEIGHT, WIDTH), np.nan, dtype=np.float32)
    second_data[0, 0] = -1.0
    second = make_disparity(second_data)
    backend.temporal('temporal:0', first, options)
    result = backend.temporal('temporal:0', second, options)
    exported = backend.export_host(result.data)
    assert np.isfinite(exported).all()
    assert np.allclose(exported, 4.0)


def median_reference(data: Any, size: int,
                     mode: Literal['edge', 'reflect']) -> Any:
    radius = size // 2
    padded = np.pad(data, radius, mode=mode)
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (size, size))
    return np.median(windows, axis=(-2, -1)).astype(data.dtype)


def filter_probe(dtype: Any, rows: int = 17,
                 columns: int = 13) -> Any:
    rng = np.random.default_rng(20261116)
    values = rng.integers(0, 200, size=(rows, columns))
    return values.astype(dtype)


@pytest.mark.parametrize('ksize', (3, 5, 7, 15))
def test_cpu_median_blur_uses_replicate_padding(ksize: int) -> None:
    data = filter_probe(np.float32)
    actual = cpu_median_blur(
        data, MedianBlurOptions(enabled=True, ksize=ksize))
    expected = median_reference(data, ksize, 'edge')
    reflected = median_reference(data, ksize, 'reflect')

    assert np.array_equal(actual, expected)
    assert not np.array_equal(expected, reflected)


@pytest.mark.parametrize('size', range(1, 16))
def test_ellipse_footprint_matches_opencv(size: int) -> None:
    expected = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (size, size)).astype(bool)
    assert np.array_equal(ellipse_footprint(size), expected)


@pytest.mark.parametrize('ksize', (3, 5, 7, 15))
@pytest.mark.parametrize('dtype', (np.float32, np.uint8),
                         ids=('float32', 'uint8'))
def test_median_blur_matches_cpu_replicate_padding(
        backend_case: BackendCase, ksize: int, dtype: Any) -> None:
    data = filter_probe(dtype)
    options = MedianBlurOptions(enabled=True, ksize=ksize)
    expected = cpu_median_blur(data, options)
    result = backend_case.backend.median_blur(
        Buffer.host(data, BufferRole.DISPARITY), options)
    exported = backend_case.backend.export_host(result)

    assert exported.dtype == expected.dtype
    assert np.array_equal(exported, expected)


@pytest.mark.parametrize(
    ('kernel_size', 'iterations'),
    ((3, 1), (5, 1), (7, 1), (15, 1), (5, 2)))
def test_morph_close_matches_cpu_ellipse_footprint(
        backend_case: BackendCase, kernel_size: int,
        iterations: int) -> None:
    rng = np.random.default_rng(20261116)
    data = rng.integers(-2, 24, size=(17, 13)).astype(np.float32)
    options = MorphCloseOptions(
        enabled=True, kernel_size=kernel_size, iterations=iterations)
    expected = cpu_morph_close(data, options)
    result = backend_case.backend.morph_close(
        make_disparity(data, FrameGeometry.identity(13, 17)), options)
    exported = backend_case.backend.export_host(result.data)
    validity = backend_case.backend.export_host(
        result.validity).astype(bool)

    assert np.array_equal(exported, expected)
    assert np.array_equal(validity, np.isfinite(exported) & (exported > 0))


def test_disparity_effects_keep_validity_consistent(
        backend_case: BackendCase) -> None:
    data = np.array([
        [2.0, 0.0, np.nan, 4.0],
        [6.0, -4.0, 4.0, 0.0],
        [8.0, 10.0, np.inf, 12.0],
    ], dtype=np.float32)
    stale = np.ones((HEIGHT, WIDTH), dtype=bool)
    frame = make_disparity(data, validity=stale)
    backend = backend_case.backend

    results = [
        backend.morph_close(
            frame, MorphCloseOptions(
                enabled=True, kernel_size=3, iterations=1)),
        backend.temporal(
            'validity', frame,
            TemporalOptions(enabled=True, method='median', window=3)),
        backend.resize_disparity(frame, 8, 6),
    ]

    for result in results:
        values = backend.export_host(result.data)
        valid = backend.export_host(result.validity).astype(bool)
        assert np.array_equal(
            valid, np.isfinite(values) & (values > 0))


class FixedMatchBackend:
    def __init__(self, backend: Any, frame: DisparityFrame):
        self._backend = backend
        self._data = frame.data
        assert frame.validity is not None
        self._validity = frame.validity

    def __getattr__(self, name: str) -> Any:
        return getattr(self._backend, name)

    def match(self, pair: Any, options: Any) -> DisparityFrame:
        return DisparityFrame(
            Buffer.host(np.array(self._data.data, copy=True),
                        BufferRole.DISPARITY),
            pair.geometry,
            Buffer.host(np.array(self._validity.data, copy=True),
                        BufferRole.VALIDITY))


class GeneratedMatchBackend:
    def __init__(self, backend: Any, value: float):
        self._backend = backend
        self.value = value

    def __getattr__(self, name: str) -> Any:
        return getattr(self._backend, name)

    def match(self, pair: Any, options: Any) -> DisparityFrame:
        data = Buffer.host(
            np.full((pair.geometry.height, pair.geometry.width),
                    self.value, dtype=np.float32),
            BufferRole.DISPARITY)
        return DisparityFrame(
            data, pair.geometry, self._backend.validity_mask(data))


def pointcloud_plan(width: int, height: int,
                    stages: list[dict[str, Any]]) -> PipelinePlan:
    cfg = scenario_config('baseline')
    cfg['pipeline'] = [
        {'capture': {
            'index': 0,
            'width': width * 2,
            'height': height,
            'fps': 30,
            'fourcc': 'YUYV',
        }},
        *stages,
        {'depth': {
            'window': 'depth',
            'mode': 'pointcloud',
            'display': 'grayscale',
            'max_depth': 5.0,
        }},
    ]
    return pipeline_plan(cfg)


def coordinate_images(width: int, height: int) -> tuple[np.ndarray,
                                                       np.ndarray]:
    rows, columns = np.mgrid[0:height, 0:width]
    left = np.stack(
        (columns % 256, rows % 256, (columns + rows) % 256),
        axis=2).astype(np.uint8)
    return left, left.copy()


def assert_points_match_geometry(
        backend_case: BackendCase, result: Any,
        expected_geometry: FrameGeometry) -> None:
    points = result.points
    assert points is not None
    assert points.validity is not None
    data = backend_case.backend.export_host(
        result.disparity.data).astype(np.float64)
    height, width = data.shape
    rows, columns = np.mgrid[0:height, 0:width]
    homogeneous = np.stack(
        (columns, rows, data, np.ones_like(data)), axis=2)
    effective_q = expected_geometry.effective_q(
        backend_case.geometry.Q)
    with np.errstate(divide='ignore', invalid='ignore'):
        projected = homogeneous @ effective_q.T
        expected = projected[..., :3] / projected[..., 3:4]
        expected_z = FOCAL * BASELINE / (
            expected_geometry.transform[2, 2] * data)

    exported = backend_case.backend.export_host(points.data)
    valid = backend_case.backend.export_host(
        points.validity).astype(bool)
    assert exported.shape == (height, width, 3)
    assert np.allclose(
        exported[valid], expected[valid], rtol=1e-4, atol=1e-4)
    assert np.allclose(
        exported[..., 2][valid], expected_z[valid],
        rtol=1e-4, atol=1e-4)

    reprojected = backend_case.backend.reproject(
        result.disparity, backend_case.geometry)
    assert np.allclose(
        backend_case.backend.export_host(reprojected.data),
        exported, rtol=1e-5, atol=1e-5)
    assert np.array_equal(
        backend_case.backend.export_host(reprojected.validity), valid)


def test_pipeline_recomputes_validity_after_filters(
        backend_case: BackendCase) -> None:
    cfg = scenario_config('baseline')
    cfg['pipeline'] = [
        cfg['pipeline'][0],
        {'denoising': {
            'enabled': True, 'h': 1.0, 'template_window_size': 3,
            'search_window_size': 5}},
        {'median_blur': {'enabled': True, 'ksize': 3}},
        cfg['pipeline'][1],
        {'denoising': {
            'enabled': True, 'h': 1.0, 'template_window_size': 3,
            'search_window_size': 5}},
        {'median_blur': {'enabled': True, 'ksize': 3}},
        {'morph_close': {
            'enabled': True, 'kernel_size': 3, 'iterations': 1}},
        {'temporal': {'enabled': True, 'method': 'median', 'window': 3}},
        {'roi': {'enabled': True, 'top': 1, 'left': 1,
                 'right': 1, 'bottom': 1}},
        cfg['pipeline'][2],
    ]
    plan = pipeline_plan(cfg)
    data = np.array([
        [2.0, 0.0, np.nan, 4.0],
        [6.0, -4.0, 4.0, 0.0],
        [8.0, 10.0, np.inf, 12.0],
    ], dtype=np.float32)
    stale = np.ones((HEIGHT, WIDTH), dtype=bool)
    backend = FixedMatchBackend(
        backend_case.backend, make_disparity(data, validity=stale))
    pipeline = Pipeline(
        plan, cast(ComputeBackend, backend), backend_case.geometry)
    left = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    right = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    result = pipeline.run(stereo_pair(left, right))

    for frame in (result.disparity, result.depth):
        assert frame is not None
        values = backend_case.backend.export_host(frame.data)
        valid = backend_case.backend.export_host(
            frame.validity).astype(bool)
        assert np.array_equal(
            valid, np.isfinite(values) & (values > 0))


def test_pipeline_geometry_matrix_across_backends(
        sized_backend_case: BackendCase) -> None:
    width, height = sized_backend_case.geometry.image_size
    full = FrameGeometry.identity(width, height)
    disparity_stage = scenario_config('baseline')['pipeline'][1]
    downsample_stage = {'downsample': {'enabled': True, 'scale': 0.5}}
    upsample_stage = {'upsample': {'enabled': True}}
    roi_one = {'roi': {
        'enabled': True, 'top': 3, 'left': 5, 'right': 7, 'bottom': 9}}
    roi_two = {'roi': {
        'enabled': True, 'top': 1, 'left': 2, 'right': 4, 'bottom': 6}}

    down_width, down_height = resize_dimensions(width, height, 0.5)
    down = full.rescaled(down_width, down_height)
    up_width = max(1, int(down_width * (width / down_width) + 0.5))
    up_height = max(1, int(down_height * (height / down_height) + 0.5))
    up = down.rescaled(
        up_width, up_height, disparity_scale=up_width / down_width)

    cropped = full.translated(5, 3, width - 12, height - 12)
    crop_width, crop_height = resize_dimensions(
        cropped.width, cropped.height, 0.5)
    crop_down = cropped.rescaled(crop_width, crop_height)
    crop_up_width = max(
        1, int(crop_width * (cropped.width / crop_width) + 0.5))
    crop_up_height = max(
        1, int(crop_height * (cropped.height / crop_height) + 0.5))
    crop_up = crop_down.rescaled(
        crop_up_width, crop_up_height,
        disparity_scale=crop_up_width / crop_width)

    after_resize = up.translated(
        5, 3, up.width - 12, up.height - 12)
    after_resize = after_resize.translated(
        2, 1, after_resize.width - 6, after_resize.height - 7)
    image_roi = full.translated(
        5, 3, width - 12, height - 12).translated(
            2, 1, width - 18, height - 19)

    cases = [
        ('downsample_only', [downsample_stage, disparity_stage], down),
        ('downsample_upsample',
         [downsample_stage, disparity_stage, upsample_stage], up),
        ('roi_before_downsample',
         [roi_one, downsample_stage, disparity_stage], crop_down),
        ('roi_before_downsample_upsample',
         [roi_one, downsample_stage, disparity_stage, upsample_stage],
         crop_up),
        ('roi_after_resize',
         [downsample_stage, disparity_stage, upsample_stage,
          roi_one, roi_two], after_resize),
        ('image_roi_only', [roi_one, roi_two, disparity_stage], image_roi),
    ]
    left, right = coordinate_images(width, height)
    for label, stages, expected in cases:
        plan = pointcloud_plan(width, height, stages)
        generated = GeneratedMatchBackend(sized_backend_case.backend, 8.0)
        pipeline = Pipeline(
            plan, cast(ComputeBackend, generated),
            sized_backend_case.geometry)
        result = pipeline.run(stereo_pair(left, right))
        assert result.points is not None, label
        extent = (expected.width, expected.height)
        assert result.disparity.data.extent == extent, label
        assert result.color.extent == extent, label
        assert result.points.data.extent == extent, label
        assert result.color.layout.layout == LayoutKind.HWC, label
        assert result.points.data.layout.layout == LayoutKind.HWC, label
        assert np.allclose(
            result.disparity.geometry.transform, expected.transform,
            rtol=1e-12, atol=1e-12), label
        assert_points_match_geometry(
            sized_backend_case, result, expected)

        if label == 'image_roi_only':
            left_rect = sized_backend_case.backend.export_host(
                result.left_rect)
            color = sized_backend_case.backend.export_host(result.color)
            assert np.array_equal(
                color, left_rect[4:height - 15, 7:width - 11])


def test_export_host_returns_canonical_hwc_and_color_order(
        backend_case: BackendCase) -> None:
    bgr = np.array([
        [[10, 20, 30], [40, 50, 60]],
        [[70, 80, 90], [100, 110, 120]],
    ], dtype=np.uint8)
    buffer = Buffer.host(
        bgr, BufferRole.RECTIFIED_EYE, channel_order='bgr')
    layout = buffer.layout
    assert layout.layout == LayoutKind.HWC
    assert layout.shape == (2, 2, 3)
    assert backend_case.backend.export_host(buffer).shape == (2, 2, 3)
    assert np.array_equal(backend_case.backend.export_host(buffer), bgr)
    assert np.array_equal(
        backend_case.backend.export_host(buffer, 'bgr'), bgr)
    rgb = backend_case.backend.export_host(buffer, 'rgb')
    assert np.array_equal(rgb, bgr[..., ::-1])

    rgb_buffer = Buffer.host(
        bgr[..., ::-1], BufferRole.RECTIFIED_EYE, channel_order='rgb')
    assert np.array_equal(
        backend_case.backend.export_host(rgb_buffer, 'bgr'), bgr)

    data = np.array([
        [2.0, 4.0, 6.0, 8.0],
        [10.0, 12.0, 14.0, 16.0],
        [18.0, 20.0, 22.0, 24.0],
    ], dtype=np.float32)
    points = backend_case.backend.reproject(
        make_disparity(data), backend_case.geometry)
    exported = backend_case.backend.export_host(points.data)
    assert points.data.layout.layout == LayoutKind.HWC
    assert points.data.layout.channel_order == 'xyz'
    assert np.array_equal(
        backend_case.backend.export_host(points.data, 'bgr'), exported)
    if points.data.layout.storage_shape is not None:
        assert points.data.layout.storage_shape[:2] == (HEIGHT, WIDTH)
        assert points.data.layout.storage_shape[2] >= 3


def test_reproject_retained_result_after_newer_frame(
        backend_case: BackendCase) -> None:
    disparity_stage = scenario_config('baseline')['pipeline'][1]
    plan = pointcloud_plan(WIDTH, HEIGHT, [disparity_stage])
    generated = GeneratedMatchBackend(backend_case.backend, 8.0)
    pipeline = Pipeline(
        plan, cast(ComputeBackend, generated), backend_case.geometry)
    left, right = coordinate_images(WIDTH, HEIGHT)

    first = pipeline.run(stereo_pair(left, right))
    assert first.points is not None
    assert first.points.validity is not None
    first_points = backend_case.backend.export_host(first.points.data)
    first_valid = backend_case.backend.export_host(first.points.validity)

    generated.value = 4.0
    second = pipeline.run(stereo_pair(left, right))
    assert second.points is not None
    second_points = backend_case.backend.export_host(second.points.data)
    assert not np.allclose(second_points, first_points)

    retained = backend_case.backend.reproject(
        first.disparity, backend_case.geometry)
    assert np.allclose(
        backend_case.backend.export_host(retained.data), first_points,
        rtol=1e-5, atol=1e-5)
    assert np.array_equal(
        backend_case.backend.export_host(retained.validity), first_valid)
