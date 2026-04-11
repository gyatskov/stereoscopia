"""Stereo geometry and offline camera-calibration estimators."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np

from .contracts import Array, StereoGeometry

__all__ = [
    'BoardPair',
    'BoardSpec',
    'CalibrationError',
    'CameraIntrinsics',
    'IntrinsicCalibration',
    'StereoCalibration',
    'StereoFit',
    'StereoGeometry',
    'StereoValidation',
    'build_geometry',
    'calibration_section',
    'estimate_intrinsics',
    'evaluate_stereo',
    'fit_stereo',
    'median_pinhole_intrinsics',
    'pinhole_intrinsics',
    'split_holdout',
]


class CalibrationError(ValueError):
    """A calibration input or result cannot produce a usable rig."""


def _float_array(value: Any, shape: tuple[int, ...], name: str) -> Array:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape:
        raise CalibrationError(f'{name} must have shape {shape}, '
                               f'got {array.shape}')
    if not np.isfinite(array).all():
        raise CalibrationError(f'{name} must contain finite values')
    return array


def _camera_matrix(camera: dict[str, Any]) -> Array:
    return np.array([[camera['fx'], 0.0, camera['cx']],
                     [0.0, camera['fy'], camera['cy']],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def _calibration_translation(calib: dict[str, Any]) -> tuple[Array, float]:
    translation = calib.get('translation')
    if translation is not None:
        flat = np.asarray(translation, dtype=np.float64).reshape(-1)
        if flat.shape != (3,):
            raise CalibrationError(
                'calibration.translation must contain 3 values')
        if not np.isfinite(flat).all():
            raise CalibrationError(
                'calibration.translation must contain finite values')
        vector = flat.reshape(3, 1)
        baseline = float(np.linalg.norm(vector))
        if not math.isfinite(baseline) or baseline <= 0.0:
            raise CalibrationError(
                'calibration.translation must have non-zero length')
        if float(vector[0, 0]) >= 0.0:
            raise CalibrationError(
                'calibration.translation must put the right eye on the '
                'positive x side of the left eye; its x component must be '
                'negative. Check the eye order.')
        return vector, baseline
    baseline = float(calib['baseline'])
    if not math.isfinite(baseline) or baseline <= 0.0:
        raise CalibrationError('calibration.baseline must be positive')
    return np.array([[-baseline], [0.0], [0.0]], dtype=np.float64), baseline


def build_geometry(calib: dict[str, Any], frame_width: int,
                   frame_height: int) -> StereoGeometry:
    orig_w = frame_width // 2
    orig_h = frame_height
    calib_w, calib_h = calib['image_size']

    K_left = _camera_matrix(calib['left'])
    K_right = _camera_matrix(calib['right'])

    scale_x = orig_w / calib_w
    scale_y = orig_h / calib_h

    for K in (K_left, K_right):
        K[0, 0] *= scale_x
        K[0, 2] *= scale_x
        K[1, 1] *= scale_y
        K[1, 2] *= scale_y

    D_left = np.array(calib['left']['distortion'], dtype=np.float64)
    D_right = np.array(calib['right']['distortion'], dtype=np.float64)

    R = np.array(calib['rotation'], dtype=np.float64)
    T, baseline = _calibration_translation(calib)

    flags = cv2.CALIB_ZERO_DISPARITY if calib['zero_disparity'] else 0
    img_size = (orig_w, orig_h)
    R1, R2, P1, P2, Q = cv2.stereoRectify(
        K_left, D_left, K_right, D_right, img_size, R, T,
        flags=flags, alpha=calib['alpha'])[:5]

    left_map_x, left_map_y = cv2.initUndistortRectifyMap(
        K_left, D_left, R1, P1, img_size, cv2.CV_32FC1)
    right_map_x, right_map_y = cv2.initUndistortRectifyMap(
        K_right, D_right, R2, P2, img_size, cv2.CV_32FC1)

    return StereoGeometry(left_map_x, left_map_y, right_map_x, right_map_y, Q,
                          float(P1[0, 0]), baseline)


@dataclass(frozen=True)
class BoardSpec:
    """Inner-corner checkerboard dimensions and square width in metres."""

    columns: int
    rows: int
    square_size: float

    def __post_init__(self) -> None:
        if self.columns < 2 or self.rows < 2:
            raise CalibrationError(
                'checkerboard must have at least 2x2 inner corners')
        if not math.isfinite(self.square_size) or self.square_size <= 0.0:
            raise CalibrationError('checkerboard square size must be positive')

    @property
    def corner_count(self) -> int:
        return self.columns * self.rows

    def object_points(self) -> Array:
        points = np.zeros((self.corner_count, 3), dtype=np.float32)
        points[:, :2] = np.mgrid[
            0:self.columns, 0:self.rows].T.reshape(-1, 2)
        points[:, :2] *= float(self.square_size)
        return points


@dataclass(frozen=True)
class BoardPair:
    """Synchronized checkerboard corner observations, one per eye."""

    left: Array
    right: Array

    def __post_init__(self) -> None:
        left = np.asarray(self.left, dtype=np.float64).reshape(-1, 2)
        right = np.asarray(self.right, dtype=np.float64).reshape(-1, 2)
        if left.shape != right.shape:
            raise CalibrationError(
                'left and right checkerboard observations must match')
        if left.size == 0 or not (np.isfinite(left).all() and
                                  np.isfinite(right).all()):
            raise CalibrationError(
                'checkerboard observations must be finite and non-empty')
        object.__setattr__(self, 'left', left)
        object.__setattr__(self, 'right', right)


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: Array

    def __post_init__(self) -> None:
        distortion = np.asarray(self.distortion, dtype=np.float64).reshape(-1)
        values = np.array([self.fx, self.fy, self.cx, self.cy],
                          dtype=np.float64)
        if not np.isfinite(values).all() or not np.isfinite(distortion).all():
            raise CalibrationError('camera intrinsics must be finite')
        if self.fx <= 0.0 or self.fy <= 0.0:
            raise CalibrationError('camera focal lengths must be positive')
        object.__setattr__(self, 'distortion', distortion)

    @property
    def matrix(self) -> Array:
        return np.array([[self.fx, 0.0, self.cx],
                         [0.0, self.fy, self.cy],
                         [0.0, 0.0, 1.0]], dtype=np.float64)

    def as_config(self) -> dict[str, Any]:
        return {
            'fx': float(self.fx),
            'fy': float(self.fy),
            'cx': float(self.cx),
            'cy': float(self.cy),
            'distortion': [float(value) for value in self.distortion],
        }


@dataclass(frozen=True)
class IntrinsicCalibration:
    intrinsics: CameraIntrinsics
    rms: float
    views: int


@dataclass(frozen=True)
class StereoFit:
    rotation: Array
    translation: Array
    rms: float


@dataclass(frozen=True)
class StereoValidation:
    rms: float
    vertical_mean: float
    vertical_max: float
    pairs: int


@dataclass(frozen=True)
class StereoCalibration:
    left: CameraIntrinsics
    right: CameraIntrinsics
    rotation: Array
    translation: Array
    image_size: tuple[int, int]
    fit: StereoFit
    validation: StereoValidation
    fit_pairs: int
    holdout_pairs: int
    left_intrinsics_rms: float | None = None
    right_intrinsics_rms: float | None = None
    method: str = 'checkerboard'

    @property
    def baseline(self) -> float:
        return float(np.linalg.norm(self.translation))


def _validate_intrinsics(intrinsics: CameraIntrinsics,
                         image_size: tuple[int, int],
                         label: str) -> CameraIntrinsics:
    width, height = image_size
    limit_x = max(float(width), 1.0)
    limit_y = max(float(height), 1.0)
    if not (-limit_x <= intrinsics.cx <= 2.0 * limit_x and
            -limit_y <= intrinsics.cy <= 2.0 * limit_y):
        raise CalibrationError(
            f'{label} principal point is outside a plausible image extent')
    if not (0.05 * min(width, height) <= intrinsics.fx <=
            20.0 * max(width, height)):
        raise CalibrationError(f'{label} focal length is implausible')
    if not (0.05 * min(width, height) <= intrinsics.fy <=
            20.0 * max(width, height)):
        raise CalibrationError(f'{label} focal length is implausible')
    return intrinsics


def _check_corners(points: Sequence[Array], board: BoardSpec,
                   label: str) -> list[Array]:
    expected = board.corner_count
    checked: list[Array] = []
    for index, observation in enumerate(points):
        array = np.asarray(
            observation, dtype=np.float64).reshape(-1, 2)
        if array.shape != (expected, 2):
            raise CalibrationError(
                f'{label} observation {index} must contain {expected} corners')
        if not np.isfinite(array).all():
            raise CalibrationError(
                f'{label} observation {index} contains non-finite corners')
        checked.append(array)
    return checked


def estimate_intrinsics(board: BoardSpec, observations: Sequence[Array],
                        image_size: tuple[int, int]) -> IntrinsicCalibration:
    """Fit one camera from varied checkerboard views."""
    if len(observations) < 3:
        raise CalibrationError(
            'checkerboard intrinsics need at least 3 board views')
    corners = _check_corners(observations, board, 'intrinsics')
    object_points = [board.object_points() for _ in corners]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                100, 1e-9)
    try:
        rms, matrix, distortion, _rvecs, _tvecs = cv2.calibrateCamera(
            object_points,
            [np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
             for points in corners],
            image_size, None, None, criteria=criteria)
    except cv2.error as exc:
        raise CalibrationError(
            f'OpenCV camera calibration failed: {exc}') from exc
    if not math.isfinite(float(rms)):
        raise CalibrationError('OpenCV camera calibration produced no error')
    intrinsics = CameraIntrinsics(
        float(matrix[0, 0]), float(matrix[1, 1]),
        float(matrix[0, 2]), float(matrix[1, 2]),
        np.asarray(distortion, dtype=np.float64).reshape(-1))
    _validate_intrinsics(intrinsics, image_size, 'intrinsics')
    return IntrinsicCalibration(intrinsics, float(rms), len(corners))


def pinhole_intrinsics(values: Any, image_size: tuple[int, int],
                       *, pixel_corner_origin: bool = False
                       ) -> CameraIntrinsics:
    """Validate an AnyCalib pinhole prediction and express it in OpenCV axes.

    AnyCalib's coordinate origin is the top-left corner of the top-left pixel,
    while OpenCV uses that pixel's centre as ``(0, 0)``.
    ``pixel_corner_origin`` shifts the principal point accordingly and leaves
    the focal lengths alone.
    """
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.shape != (4,) or not np.isfinite(array).all():
        raise CalibrationError(
            'pinhole intrinsics must be four finite values: fx, fy, cx, cy')
    fx, fy, cx, cy = (float(value) for value in array)
    if pixel_corner_origin:
        cx -= 0.5
        cy -= 0.5
    intrinsics = CameraIntrinsics(fx, fy, cx, cy, np.zeros(5))
    return _validate_intrinsics(intrinsics, image_size, 'pinhole')


def median_pinhole_intrinsics(
        predictions: Sequence[Any], image_size: tuple[int, int],
        *, pixel_corner_origin: bool = False) -> CameraIntrinsics:
    if not predictions:
        raise CalibrationError('no pinhole intrinsics predictions to combine')
    validated = [
        pinhole_intrinsics(
            prediction, image_size,
            pixel_corner_origin=pixel_corner_origin)
        for prediction in predictions]
    values = np.array(
        [[item.fx, item.fy, item.cx, item.cy] for item in validated],
        dtype=np.float64)
    median = np.median(values, axis=0)
    return pinhole_intrinsics(
        median, image_size, pixel_corner_origin=False)


def _check_rotation(rotation: Array) -> None:
    should_be_identity = rotation @ rotation.T
    if not np.allclose(should_be_identity, np.eye(3), atol=1e-3):
        raise CalibrationError('stereo rotation is not orthonormal')
    if float(np.linalg.det(rotation)) <= 0.0:
        raise CalibrationError('stereo rotation is not a proper rotation')


def _check_translation(translation: Array, baseline: float) -> None:
    if not math.isfinite(baseline) or baseline <= 1e-5:
        raise CalibrationError('measured stereo baseline is degenerate')
    if baseline > 5.0:
        raise CalibrationError(
            'measured stereo baseline is implausibly large for this rig')
    if float(translation.reshape(3)[0]) >= 0.0:
        raise CalibrationError(
            'measured translation puts the right eye left of the left eye; '
            'the stereo depth pipeline expects the right eye to be on the '
            'positive x side. Check the eye order.')


def split_holdout(items: Sequence[Any],
                  holdout: int) -> tuple[list[Any], list[Any]]:
    if holdout < 0:
        raise CalibrationError('holdout size must not be negative')
    if len(items) - holdout < 3:
        raise CalibrationError(
            'at least 3 board pairs must remain for the stereo fit')
    return list(items[:-holdout]) if holdout else list(items), (
        list(items[-holdout:]) if holdout else [])


def fit_stereo(board: BoardSpec, pairs: Sequence[BoardPair],
               left: CameraIntrinsics, right: CameraIntrinsics,
               image_size: tuple[int, int]) -> StereoFit:
    """Fit the relative pose from synchronized board observations."""
    if len(pairs) < 3:
        raise CalibrationError(
            'stereo calibration needs at least 3 board pairs')
    left_corners = _check_corners([pair.left for pair in pairs], board, 'left')
    right_corners = _check_corners(
        [pair.right for pair in pairs], board, 'right')
    object_points = [board.object_points() for _ in pairs]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                200, 1e-9)
    try:
        rms, _kl, _dl, _kr, _dr, rotation, translation, _e, _f = (
            cv2.stereoCalibrate(
                object_points,
                [np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
                 for points in left_corners],
                [np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
                 for points in right_corners],
                left.matrix, left.distortion,
                right.matrix, right.distortion, image_size,
                flags=cv2.CALIB_FIX_INTRINSIC, criteria=criteria))
    except cv2.error as exc:
        raise CalibrationError(
            f'OpenCV stereo calibration failed: {exc}') from exc

    rotation = _float_array(rotation, (3, 3), 'stereo rotation')
    translation = _float_array(
        translation, (3, 1), 'stereo translation')
    _check_rotation(rotation)
    _check_translation(
        translation, float(np.linalg.norm(translation)))
    if not math.isfinite(float(rms)):
        raise CalibrationError('stereo calibration produced no error')
    return StereoFit(rotation, translation, float(rms))


def _rectified_points(points: Array, matrix: Array, distortion: Array,
                      rectification: Array, projection: Array) -> Array:
    rectified = cv2.undistortPoints(
        np.asarray(points, dtype=np.float32).reshape(-1, 1, 2),
        matrix, distortion, R=rectification, P=projection)
    return np.asarray(rectified, dtype=np.float64).reshape(-1, 2)


def _reprojection_errors(board: BoardSpec, pair: BoardPair,
                         left: CameraIntrinsics, right: CameraIntrinsics,
                         rotation: Array, translation: Array) -> Array:
    object_points = board.object_points().astype(np.float64)
    ok, left_rvec, left_tvec = cv2.solvePnP(
        object_points, pair.left.astype(np.float32),
        left.matrix, left.distortion, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise CalibrationError('could not recover a held-out board pose')
    left_projected, _ = cv2.projectPoints(
        object_points, left_rvec, left_tvec,
        left.matrix, left.distortion)
    left_error = (
        left_projected.reshape(-1, 2) - pair.left.astype(np.float64))

    left_rotation, _ = cv2.Rodrigues(left_rvec)
    right_rotation = rotation @ left_rotation
    right_translation = rotation @ left_tvec.reshape(3, 1) + translation
    right_rvec, _ = cv2.Rodrigues(right_rotation)
    right_projected, _ = cv2.projectPoints(
        object_points, right_rvec, right_translation,
        right.matrix, right.distortion)
    right_error = (
        right_projected.reshape(-1, 2) - pair.right.astype(np.float64))
    return np.concatenate((left_error, right_error), axis=0).reshape(-1)


def evaluate_stereo(board: BoardSpec, pairs: Sequence[BoardPair],
                    left: CameraIntrinsics, right: CameraIntrinsics,
                    image_size: tuple[int, int], rotation: Array,
                    translation: Array) -> StereoValidation:
    """Measure held-out reprojection and vertical epipolar alignment."""
    if not pairs:
        return StereoValidation(0.0, 0.0, 0.0, 0)
    left_corners = _check_corners([pair.left for pair in pairs], board, 'left')
    right_corners = _check_corners(
        [pair.right for pair in pairs], board, 'right')
    flags = cv2.CALIB_ZERO_DISPARITY
    r1, r2, p1, p2, _q = cv2.stereoRectify(
        left.matrix, left.distortion, right.matrix, right.distortion,
        image_size, rotation, translation, flags=flags, alpha=0.0)[:5]

    squared_errors: list[Array] = []
    vertical_offsets: list[Array] = []
    for pair in pairs:
        squared_errors.append(np.square(_reprojection_errors(
            board, pair, left, right, rotation, translation)))
        left_rect = _rectified_points(
            pair.left, left.matrix, left.distortion, r1, p1)
        right_rect = _rectified_points(
            pair.right, right.matrix, right.distortion, r2, p2)
        vertical_offsets.append(np.abs(left_rect[:, 1] - right_rect[:, 1]))
    all_squares = np.concatenate(squared_errors)
    vertical = np.concatenate(vertical_offsets)
    return StereoValidation(
        float(np.sqrt(np.mean(all_squares))),
        float(np.mean(vertical)),
        float(np.max(vertical)),
        len(pairs))


def calibration_section(calibration: StereoCalibration, *,
                        zero_disparity: bool = True,
                        alpha: float = 0.0) -> dict[str, Any]:
    width, height = calibration.image_size
    left = calibration.left.as_config()
    right = calibration.right.as_config()
    for camera in (left, right):
        camera['h_fov'] = math.degrees(
            2.0 * math.atan(width / (2.0 * camera['fx'])))
        camera['v_fov'] = math.degrees(
            2.0 * math.atan(height / (2.0 * camera['fy'])))
    translation = [float(value) for value in
                   calibration.translation.reshape(3)]
    return {
        'image_size': [int(width), int(height)],
        'left': left,
        'right': right,
        'rotation': [[float(value) for value in row]
                     for row in calibration.rotation],
        'translation': translation,
        'baseline': calibration.baseline,
        'zero_disparity': bool(zero_disparity),
        'alpha': float(alpha),
    }
