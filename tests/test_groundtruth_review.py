from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from stereoscopia.calibration import build_geometry

from .runtime import build_pipeline, stereo_pair
from .synthetic import (CAPTURE_WIDTH, DISTORTED_CALIBRATION, FRAME_HEIGHT,
                        GROUNDTRUTH_DIR, RECTIFY_GROUNDTRUTH, groundtruth_dir,
                        load_saved_frames, scenario_config, scenario_pipeline)

REFERENCE_ROOT = Path(__file__).resolve().parent / 'reference' / 'pre_rewrite'
REFERENCE_DATA_DIR = REFERENCE_ROOT / 'data'
REFERENCE_GROUNDTRUTH_DIR = REFERENCE_ROOT / 'groundtruth'
NON_ROI_SCENARIOS = ('baseline', 'downsample_upsample')


def load_reference_frames() -> tuple[Any, Any]:
    left = cv2.imread(
        str(REFERENCE_DATA_DIR / 'left.png'), cv2.IMREAD_UNCHANGED)
    right = cv2.imread(
        str(REFERENCE_DATA_DIR / 'right.png'), cv2.IMREAD_UNCHANGED)
    if left is None or right is None:
        raise FileNotFoundError(
            f'missing reference frames in {REFERENCE_DATA_DIR}')
    return left, right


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


def run_reference_pipeline(scenario: str) -> tuple[Any, Any, Any]:
    left, right = load_reference_frames()
    cfg = scenario_config(scenario)
    pipeline, backend = build_pipeline(cfg)
    result = pipeline.run(stereo_pair(left, right))
    geometry = build_geometry(
        cfg['calibration'], CAPTURE_WIDTH, FRAME_HEIGHT)
    points = backend.reproject(result.disparity, geometry)
    return result, result.left_rect.data, points.data.data


def effects_roi() -> dict[str, int]:
    for stage in scenario_pipeline('effects'):
        if 'roi' in stage:
            return stage['roi']
    raise AssertionError('effects scenario has no ROI stage')


def test_saved_frames_are_regenerated_with_one_level_differences() -> None:
    left, right = load_saved_frames()
    reference_left, reference_right = load_reference_frames()
    for label, current, reference in (
            ('left', left, reference_left),
            ('right', right, reference_right)):
        assert_close(current, reference, f'{label} frame')


@pytest.mark.parametrize('scenario', NON_ROI_SCENARIOS)
def test_non_roi_groundtruth_changes_are_input_only(scenario: str) -> None:
    result, left_rect, points = run_reference_pipeline(scenario)
    reference = REFERENCE_GROUNDTRUTH_DIR / scenario
    assert_same_bytes(
        left_rect, np.load(reference / 'left_rect.npy'),
        f'{scenario} left_rect on reference frames')
    assert_same_bytes(
        result.disparity.data.data, np.load(reference / 'disparity.npy'),
        f'{scenario} disparity on reference frames')
    np.testing.assert_allclose(
        points, np.load(reference / 'points.npy'),
        rtol=1e-6, atol=1e-5, equal_nan=True,
        err_msg=f'{scenario} points on reference frames')
    for name in ('left_rect', 'disparity', 'points'):
        current = np.load(groundtruth_dir(scenario) / f'{name}.npy')
        expected = np.load(reference / f'{name}.npy')
        assert current.shape == expected.shape, (
            f'{scenario} {name}: shape {current.shape} != {expected.shape}')


def test_effects_groundtruth_change_is_the_roi_crop() -> None:
    result, left_rect, points = run_reference_pipeline('effects')
    roi = effects_roi()
    reference = REFERENCE_GROUNDTRUTH_DIR / 'effects'
    reference_disparity = np.load(reference / 'disparity.npy')
    reference_points = np.load(reference / 'points.npy')
    reference_left = np.load(reference / 'left_rect.npy')
    rows = slice(roi['top'], reference_disparity.shape[0] - roi['bottom'])
    columns = slice(roi['left'], reference_disparity.shape[1] - roi['right'])
    assert_same_bytes(
        left_rect, reference_left, 'effects left_rect on reference frames')
    assert_same_bytes(
        result.disparity.data.data, reference_disparity[rows, columns],
        'effects disparity on reference frames')
    np.testing.assert_allclose(
        points, reference_points[rows, columns],
        rtol=1e-6, atol=1e-5, equal_nan=True,
        err_msg='effects points on reference frames')
    expected_shape = (
        reference_disparity.shape[0] - roi['top'] - roi['bottom'],
        reference_disparity.shape[1] - roi['left'] - roi['right'])
    current = np.load(groundtruth_dir('effects') / 'disparity.npy')
    assert current.shape == expected_shape, (
        f'effects disparity: shape {current.shape} != {expected_shape}')
    current_points = np.load(groundtruth_dir('effects') / 'points.npy')
    assert current_points.shape == expected_shape + (
        reference_points.shape[2],), (
        f'effects points: shape {current_points.shape}')
    current_left = np.load(groundtruth_dir('effects') / 'left_rect.npy')
    assert current_left.shape == reference_left.shape
    assert_close(current_left, reference_left, 'effects left_rect')


def test_rectification_groundtruth_changes_are_input_only() -> None:
    left, right = load_reference_frames()
    cfg = scenario_config(
        'baseline', calibration=DISTORTED_CALIBRATION)
    _, backend = build_pipeline(cfg)
    rectified = backend.rectify(stereo_pair(left, right))
    reference = REFERENCE_GROUNDTRUTH_DIR / RECTIFY_GROUNDTRUTH
    for name, actual in (
            ('left_rect', rectified.left.data),
            ('right_rect', rectified.right.data)):
        assert_same_bytes(
            actual, np.load(reference / f'{name}.npy'),
            f'{RECTIFY_GROUNDTRUTH} {name} on reference frames')


def test_every_current_fixture_has_a_reference_counterpart() -> None:
    current = {
        path.relative_to(GROUNDTRUTH_DIR)
        for path in GROUNDTRUTH_DIR.rglob('*.npy')
    }
    reference = {
        path.relative_to(REFERENCE_GROUNDTRUTH_DIR)
        for path in REFERENCE_GROUNDTRUTH_DIR.rglob('*.npy')
    }
    assert current == reference
    for name in ('left.png', 'right.png'):
        assert (REFERENCE_DATA_DIR / name).is_file()
