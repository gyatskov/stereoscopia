from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from stereoscopia.calibration import build_geometry

from .runtime import build_pipeline, run_capture, run_pair, stereo_pair
from .synthetic import (CAPTURE_WIDTH, DISTORTED_CALIBRATION, FRAME_HEIGHT,
                        RECTIFY_GROUNDTRUTH, SCENARIOS, groundtruth_dir,
                        load_saved_frames, scenario_config, synthetic_pair)


def assert_same_bytes(actual: Any, expected: Any, label: str) -> None:
    actual = np.ascontiguousarray(actual)
    expected = np.ascontiguousarray(expected)
    assert actual.dtype == expected.dtype, (
        f'{label}: dtype {actual.dtype} != {expected.dtype}')
    assert actual.shape == expected.shape, (
        f'{label}: shape {actual.shape} != {expected.shape}')
    actual_bytes = actual.view(np.uint8).ravel()
    expected_bytes = expected.view(np.uint8).ravel()
    if actual_bytes.tobytes() == expected_bytes.tobytes():
        return
    differing = np.flatnonzero(actual_bytes != expected_bytes)
    pytest.fail(
        f'{label}: {differing.size} of {actual_bytes.size} bytes differ; '
        f'first at offset {int(differing[0])}')


def assert_close(actual: Any, expected: Any, label: str) -> None:
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.dtype == expected.dtype, (
        f'{label}: dtype {actual.dtype} != {expected.dtype}')
    assert actual.shape == expected.shape, (
        f'{label}: shape {actual.shape} != {expected.shape}')
    difference = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
    assert difference.max() <= 1, (
        f'{label}: maximum byte difference {difference.max()}')


def test_synthetic_frames_match_saved_lossless_copies() -> None:
    left, right = synthetic_pair()
    saved_left, saved_right = load_saved_frames()
    assert_close(left, saved_left, 'left frame')
    assert_close(right, saved_right, 'right frame')


@pytest.mark.parametrize('scenario', SCENARIOS)
def test_cpu_pipeline_matches_groundtruth_byte_for_byte(
        scenario: str) -> None:
    left, right = load_saved_frames()
    cfg = scenario_config(scenario)
    result = run_pair(cfg, left, right)
    pipeline, backend = build_pipeline(cfg)
    geometry = build_geometry(
        cfg['calibration'], CAPTURE_WIDTH, FRAME_HEIGHT)
    points = backend.reproject(result.disparity, geometry)

    output = groundtruth_dir(scenario)
    expected = {
        'left_rect': np.load(output / 'left_rect.npy'),
        'disparity': np.load(output / 'disparity.npy'),
        'points': np.load(output / 'points.npy'),
    }
    assert_same_bytes(result.left_rect.data, expected['left_rect'],
                      'left_rect')
    assert_same_bytes(result.disparity.data.data, expected['disparity'],
                      'disparity')
    assert_same_bytes(points.data.data, expected['points'], 'points')


def test_cpu_camera_frame_pipeline_matches_groundtruth_byte_for_byte() -> None:
    left, right = load_saved_frames()
    cfg = scenario_config('baseline')
    _, backend = build_pipeline(cfg)
    result = run_pair(cfg, left, right)
    captured = run_capture(cfg, left, right)
    pipeline, _ = build_pipeline(cfg)
    camera_result = pipeline.run(captured)

    output = groundtruth_dir('baseline')
    assert_same_bytes(
        camera_result.left.data, left, 'camera frame left')
    assert_same_bytes(
        camera_result.right.data, right, 'camera frame right')
    assert_same_bytes(
        camera_result.left_rect.data, np.load(output / 'left_rect.npy'),
        'camera frame left_rect')
    assert_same_bytes(
        camera_result.disparity.data.data,
        np.load(output / 'disparity.npy'),
        'camera frame disparity')


def test_max_depth_is_render_only() -> None:
    left, right = load_saved_frames()
    low = scenario_config('baseline')
    low['pipeline'].append({'median_blur': {'enabled': True, 'ksize': 3}})
    low['pipeline'][2]['depth']['max_depth'] = 0.001
    high = scenario_config('baseline')
    high['pipeline'].append({'median_blur': {'enabled': True, 'ksize': 3}})
    high['pipeline'][2]['depth']['max_depth'] = 1000.0

    low_result = run_pair(low, left, right)
    high_result = run_pair(high, left, right)

    assert low_result.depth is not None
    assert high_result.depth is not None
    assert low_result.depth.validity is not None
    assert high_result.depth.validity is not None
    exported = np.asarray(low_result.depth.data.data)
    assert np.nanmax(exported) > low['pipeline'][2]['depth']['max_depth']
    assert_same_bytes(
        low_result.depth.data.data, high_result.depth.data.data,
        'depth')
    assert_same_bytes(
        low_result.depth.validity.data, high_result.depth.validity.data,
        'depth validity')


def test_cpu_rectification_matches_groundtruth_byte_for_byte() -> None:
    left, right = load_saved_frames()
    cfg = scenario_config(
        'baseline', calibration=DISTORTED_CALIBRATION)
    _, backend = build_pipeline(cfg)
    rectified = backend.rectify(stereo_pair(left, right))

    output = groundtruth_dir(RECTIFY_GROUNDTRUTH)
    assert_same_bytes(
        rectified.left.data, np.load(output / 'left_rect.npy'),
        'rectified left')
    assert_same_bytes(
        rectified.right.data, np.load(output / 'right_rect.npy'),
        'rectified right')
