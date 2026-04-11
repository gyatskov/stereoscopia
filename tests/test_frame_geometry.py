from __future__ import annotations

import numpy as np

from stereoscopia.contracts import FrameGeometry
from stereoscopia.pipeline import resize_dimensions



def map_point(geometry: FrameGeometry, x: float, y: float,
              disparity: float) -> np.ndarray:
    return geometry.transform @ np.array(
        [x, y, disparity, 1.0], dtype=np.float64)


def test_identity_geometry_keeps_coordinates_and_q() -> None:
    geometry = FrameGeometry.identity(320, 240)
    point = map_point(geometry, 12.0, 34.0, 5.0)
    assert np.allclose(point, [12.0, 34.0, 5.0, 1.0])
    base_q = np.arange(16, dtype=np.float64).reshape(4, 4)
    assert np.allclose(geometry.effective_q(base_q), base_q)


def test_translated_crop_maps_back_to_full_frame() -> None:
    geometry = FrameGeometry.identity(320, 240).translated(8, 6, 300, 220)
    assert (geometry.width, geometry.height) == (300, 220)
    assert np.allclose(map_point(geometry, 0.0, 0.0, 4.0), [8, 6, 4, 1])
    assert np.allclose(
        map_point(geometry, 10.0, 12.0, 4.0), [18, 18, 4, 1])


def test_rescale_preserves_full_coordinates() -> None:
    full = FrameGeometry.identity(305, 231)
    half = full.rescaled(153, 116)
    sx = 153 / 305
    sy = 116 / 231
    full_point = map_point(half, 10.0, 20.0, 8.0)
    assert np.allclose(full_point[:2], [10.0 / sx, 20.0 / sy])
    assert np.isclose(full_point[2], 8.0 / sx)


def test_crop_after_downsample_then_upsample_composes() -> None:
    full = FrameGeometry.identity(305, 231)
    downsample = full.rescaled(153, 116)
    cropped = downsample.translated(4, 3, 140, 104)
    factor_x = 305 / 153
    factor_y = 231 / 116
    upsampled = cropped.rescaled(
        int(cropped.width * factor_x + 0.5),
        int(cropped.height * factor_y + 0.5))
    scale_x = upsampled.width / cropped.width
    scale_y = upsampled.height / cropped.height

    full_point = map_point(upsampled, 5.0, 7.0, 9.0)
    expected = map_point(downsample, 4.0 + 5.0 / scale_x,
                         3.0 + 7.0 / scale_y, 9.0 / scale_x)
    assert np.allclose(full_point, expected)


def test_effective_q_composes_transform() -> None:
    base_q = np.eye(4)
    base_q[2, 3] = 100.0
    geometry = FrameGeometry.identity(64, 48).translated(2, 3).rescaled(32, 24)
    effective = geometry.effective_q(base_q)
    projected = np.array([4.0, 5.0, 6.0, 1.0])
    expected = base_q @ (geometry.transform @ projected)
    assert np.allclose(effective @ projected, expected)


def test_repeated_asymmetric_rois_accumulate_offsets() -> None:
    full = FrameGeometry.identity(313, 229)
    once = full.translated(7, 5, 313 - 7 - 11, 229 - 5 - 9)
    twice = once.translated(4, 3, once.width - 4 - 2, once.height - 3 - 6)
    assert (twice.width, twice.height) == (313 - 11 - 13, 229 - 8 - 15)
    assert np.allclose(map_point(twice, 0.0, 0.0, 6.0), [11, 8, 6, 1])
    assert np.allclose(map_point(twice, 12.0, 9.0, 6.0), [23, 17, 6, 1])


def test_roi_side_of_resize_changes_full_coordinates() -> None:
    for width, height in ((305, 231), (313, 229)):
        full = FrameGeometry.identity(width, height)
        left, top, right, bottom = 5, 3, 7, 9
        cropped = full.translated(
            left, top, width - left - right, height - top - bottom)
        crop_size = resize_dimensions(
            cropped.width, cropped.height, 0.5)
        before = cropped.rescaled(*crop_size)
        before_point = map_point(before, 10.0, 20.0, 8.0)
        assert np.allclose(before_point[:2], [
            left + 10.0 * cropped.width / crop_size[0],
            top + 20.0 * cropped.height / crop_size[1],
        ])
        assert np.isclose(
            before_point[2], 8.0 * cropped.width / crop_size[0])

        down_size = resize_dimensions(width, height, 0.5)
        down = full.rescaled(*down_size)
        after = down.translated(
            2, 1, down.width - 2 - 4, down.height - 1 - 6)
        after_point = map_point(after, 10.0, 20.0, 8.0)
        assert np.allclose(after_point[:2], [
            (2 + 10.0) * width / down_size[0],
            (1 + 20.0) * height / down_size[1],
        ])
        assert np.isclose(after_point[2], 8.0 * width / down_size[0])
        scale_x = width / down_size[0]
        scale_y = height / down_size[1]
        assert not np.isclose(scale_x, scale_y)


def test_rescale_accepts_separate_disparity_scale() -> None:
    full = FrameGeometry.identity(313, 229)
    resized = full.rescaled(157, 115, disparity_scale=0.25)
    point = map_point(resized, 10.0, 20.0, 8.0)
    assert np.allclose(point[:2], [10.0 * 313 / 157, 20.0 * 229 / 115])
    assert np.isclose(point[2], 32.0)


def test_documented_dimensions_round_half_up() -> None:
    assert resize_dimensions(305, 231, 0.5) == (153, 116)
    assert resize_dimensions(313, 229, 0.5) == (157, 115)


def test_invalid_geometry_is_rejected() -> None:
    try:
        FrameGeometry(0, 10, np.eye(4))
    except ValueError:
        pass
    else:
        raise AssertionError('zero width geometry must fail')
    try:
        FrameGeometry(10, 10, np.eye(3))
    except ValueError:
        pass
    else:
        raise AssertionError('non-4x4 transform must fail')
