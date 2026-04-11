"""Live stereo camera calibration workflow and command-line adapter."""

from __future__ import annotations

import argparse
import copy
import math
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import cv2
import numpy as np

from .backends.capture import split_capture
from .calibration import (BoardPair, BoardSpec, CalibrationError,
                          CameraIntrinsics, StereoCalibration,
                          build_geometry, calibration_section,
                          estimate_intrinsics, evaluate_stereo, fit_stereo,
                          median_pinhole_intrinsics, split_holdout)
from .camera import (OpenCvCameraSource, capture_spec, negotiated_fourcc,
                     open_camera)
from .config import pipeline_plan, save_config
from .contracts import Array, CaptureSpec, CapturedFrame, HostArray

__all__ = [
    'CalibrationCancelled',
    'CalibrationRequest',
    'CalibrationView',
    'OpenCvCalibrationView',
    'add_arguments',
    'detect_checkerboard',
    'request_from_args',
    'run_calibration',
    'run_from_args',
    'run_request',
    'write_candidate',
]

DEFAULT_PAIRS = 12
DEFAULT_VIEWS = 6
DEFAULT_MODEL_ID = 'anycalib_pinhole'
_ESCAPE = 27
_SPACE = ord(' ')
_ENTER = 13
_NEWLINE = 10


class CalibrationCancelled(RuntimeError):
    """The user cancelled capture without producing a calibration."""


class StereoSource(Protocol):
    spec: CaptureSpec

    def read(self) -> CapturedFrame | None:
        ...


class CalibrationView(Protocol):
    def show(self, left: HostArray, right: HostArray, *,
             status: str,
             left_corners: Array | None = None,
             right_corners: Array | None = None) -> None:
        ...

    def poll(self) -> int | None:
        ...

    def close(self) -> None:
        ...


class IntrinsicsPredictor(Protocol):
    def predict(self, image: HostArray) -> Any:
        ...


@dataclass(frozen=True)
class CalibrationRequest:
    mode: str
    board: BoardSpec
    config_path: Path
    output_path: Path
    pairs: int = DEFAULT_PAIRS
    views: int = DEFAULT_VIEWS
    holdout: int | None = None
    model_id: str = DEFAULT_MODEL_ID
    device: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in ('checkerboard', 'anycalib'):
            raise CalibrationError(
                f'unknown calibration mode: {self.mode}')
        if self.pairs < 4:
            raise CalibrationError(
                'at least 4 board pairs are needed to hold out validation '
                'views')
        if self.mode == 'anycalib' and self.views < 3:
            raise CalibrationError(
                'at least 3 natural-scene views are needed per eye')
        if self.holdout is not None and self.holdout < 0:
            raise CalibrationError('holdout must not be negative')
        if self.holdout_pairs > self.pairs - 3:
            raise CalibrationError(
                'holdout must leave at least 3 board pairs for the stereo '
                'solve')

    @property
    def holdout_pairs(self) -> int:
        if self.holdout is not None:
            return self.holdout
        return max(1, min(3, self.pairs // 5))


def _to_gray(image: HostArray) -> Array:
    array = np.asarray(image)
    if array.ndim == 2:
        return array
    if array.ndim == 3:
        channels = array.shape[2]
        if channels == 1:
            return array[:, :, 0]
        if channels == 3:
            return cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
        if channels == 4:
            return cv2.cvtColor(array, cv2.COLOR_BGRA2GRAY)
    raise CalibrationError(f'unsupported calibration image: {array.shape}')


def _as_uint8(image: HostArray) -> Array:
    array = np.asarray(image)
    if array.ndim == 3:
        channels = array.shape[2]
        if channels == 1:
            array = array[:, :, 0]
        elif channels == 4:
            array = cv2.cvtColor(array, cv2.COLOR_BGRA2BGR)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def _as_uint8_gray(image: HostArray) -> Array:
    gray = _to_gray(image)
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(gray)


def _detect_checkerboard_classic(gray: Array,
                                 board: BoardSpec) -> Array | None:
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    try:
        found, corners = cv2.findChessboardCorners(
            gray, (board.columns, board.rows), flags=flags)
    except cv2.error:
        return None
    if not found or corners is None:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                50, 1e-4)
    try:
        corners = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1), criteria)
    except cv2.error:
        return None
    result = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if result.shape != (board.corner_count, 2):
        return None
    return result


def _detect_checkerboard_sb(gray: Array,
                            board: BoardSpec) -> Array | None:
    """Detect without requiring a quiet zone around the white fields.

    OpenCV's sector-based detector returns non-square patterns in the opposite
    row-major order from ``findChessboardCorners``. Reverse those corners so
    both detectors keep the same object-point correspondence.
    """
    finder = getattr(cv2, 'findChessboardCornersSB', None)
    if finder is None:
        return None
    flags = (getattr(cv2, 'CALIB_CB_ACCURACY', 0) |
             getattr(cv2, 'CALIB_CB_EXHAUSTIVE', 0))
    try:
        found, corners = finder(
            gray, (board.columns, board.rows), flags=flags)
    except (cv2.error, TypeError):
        return None
    if not found or corners is None:
        return None
    result = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if result.shape != (board.corner_count, 2):
        return None
    if board.columns != board.rows:
        result = result[::-1]
    return result


def detect_checkerboard(image: HostArray,
                        board: BoardSpec) -> Array | None:
    """Return subpixel checkerboard corners or ``None`` when not found."""
    gray = _as_uint8_gray(image)
    corners = _detect_checkerboard_classic(gray, board)
    if corners is None:
        corners = _detect_checkerboard_sb(gray, board)
    return corners


def _paint(image: HostArray, status: str, corners: Array | None,
           board: BoardSpec | None, label: str) -> Array:
    array = np.asarray(image)
    if array.ndim == 3:
        channels = array.shape[2]
        if channels == 1:
            array = array[:, :, 0]
        elif channels == 4:
            array = cv2.cvtColor(array, cv2.COLOR_BGRA2BGR)
    if array.ndim == 2:
        canvas = cv2.cvtColor(array, cv2.COLOR_GRAY2BGR)
    else:
        canvas = np.array(array, copy=True)
    if canvas.dtype != np.uint8:
        canvas = np.clip(canvas, 0, 255).astype(np.uint8)
    if corners is not None and board is not None:
        points = np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)
        cv2.drawChessboardCorners(
            canvas, (board.columns, board.rows), points, True)
    cv2.putText(canvas, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(canvas, status, (8, max(24, canvas.shape[0] - 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1,
                cv2.LINE_AA)
    return canvas


class OpenCvCalibrationView:
    """Two OpenCV eye windows with corner and instruction overlays."""

    def __init__(self, window_size: tuple[int, int] = (720, 540)):
        self.window_size = window_size
        self._opened = False
        self._board: BoardSpec | None = None
        self.left_window = 'calibration left'
        self.right_window = 'calibration right'

    def _open(self) -> None:
        if self._opened:
            return
        for name in (self.left_window, self.right_window):
            cv2.namedWindow(name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(name, *self.window_size)
        self._opened = True

    def show(self, left: HostArray, right: HostArray, *,
             status: str, left_corners: Array | None = None,
             right_corners: Array | None = None) -> None:
        self._open()
        board = self._board
        cv2.imshow(
            self.left_window,
            _paint(left, status, left_corners, board, 'left'))
        cv2.imshow(
            self.right_window,
            _paint(right, status, right_corners, board, 'right'))

    def set_board(self, board: BoardSpec) -> None:
        self._board = board

    def poll(self) -> int | None:
        key = cv2.waitKey(1) & 0xFF
        if key != 255:
            return int(key)
        for name in (self.left_window, self.right_window):
            try:
                visible = cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                visible = 0
            if visible < 1:
                return _ESCAPE
        return None

    def close(self) -> None:
        for name in (self.left_window, self.right_window):
            try:
                cv2.destroyWindow(name)
            except cv2.error:
                pass
        self._opened = False


def _read_pair(source: StereoSource) -> tuple[Array, Array]:
    frame = source.read()
    if frame is None:
        raise CalibrationError('camera stopped producing calibration frames')
    try:
        left, right = split_capture(frame)
    except (TypeError, ValueError) as exc:
        raise CalibrationError(
            f'could not split the calibration frame: {exc}') from exc
    return _as_uint8(left), _as_uint8(right)


def _is_accept(key: int) -> bool:
    return key in (_SPACE, _ENTER, _NEWLINE)


def _is_cancel(key: int) -> bool:
    return key in (_ESCAPE, ord('q'), ord('Q'))


def _is_save(key: int) -> bool:
    return key in (ord('s'), ord('S'))


def _save_input_images(left: HostArray, right: HostArray,
                       status: Callable[[str], None]) -> None:
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    paths = (Path(f'L_{stamp}.jpg'), Path(f'R_{stamp}.jpg'))
    for path, image in zip(paths, (left, right)):
        try:
            saved = cv2.imwrite(str(path), image)
        except cv2.error:
            saved = False
        if not saved:
            status(f'could not save {path.name}')
            return
    status(f'saved {paths[0].name} and {paths[1].name}')


def _capture_scene_views(
        source: StereoSource, view: CalibrationView, target: int,
        status: Callable[[str], None]) -> list[tuple[Array, Array]]:
    views: list[tuple[Array, Array]] = []
    while len(views) < target:
        left, right = _read_pair(source)
        message = (
            f'AnyCalib scene {len(views) + 1}/{target}: '
            'show textured detail, Space accepts, s saves, Esc cancels')
        try:
            view.show(left, right, status=message)
        except cv2.error as exc:
            raise CalibrationError(
                f'could not show the calibration preview: {exc}') from exc
        key = view.poll()
        if key is None:
            continue
        if _is_cancel(key):
            raise CalibrationCancelled(
                'cancelled during natural-scene capture')
        if _is_save(key):
            _save_input_images(left, right, status)
            continue
        if _is_accept(key):
            views.append((left.copy(), right.copy()))
            status(f'AnyCalib scene {len(views)}/{target} accepted')
    return views


def _capture_board_pairs(
        source: StereoSource, view: CalibrationView, board: BoardSpec,
        target: int, detector: Callable[[HostArray, BoardSpec], Array | None],
        status: Callable[[str], None]) -> list[BoardPair]:
    if isinstance(view, OpenCvCalibrationView):
        view.set_board(board)
    pairs: list[BoardPair] = []
    while len(pairs) < target:
        left, right = _read_pair(source)
        left_corners = detector(left, board)
        right_corners = detector(right, board)
        both = left_corners is not None and right_corners is not None
        if both:
            detail = 'checkerboard found in both eyes'
        elif left_corners is None and right_corners is None:
            detail = 'checkerboard missing in both eyes'
        else:
            eye = 'left' if left_corners is None else 'right'
            detail = f'checkerboard missing in the {eye} eye'
        message = (
            f'Board {len(pairs) + 1}/{target}: {detail}; '
            'Space accepts, s saves, Esc cancels')
        try:
            view.show(left, right, status=message,
                      left_corners=left_corners,
                      right_corners=right_corners)
        except cv2.error as exc:
            raise CalibrationError(
                f'could not show the calibration preview: {exc}') from exc
        key = view.poll()
        if key is None:
            continue
        if _is_cancel(key):
            raise CalibrationCancelled('cancelled during board capture')
        if _is_save(key):
            _save_input_images(left, right, status)
            continue
        if not _is_accept(key):
            continue
        if not both:
            status('not accepted: the checkerboard must be visible in '
                   'both eyes')
            continue
        assert left_corners is not None and right_corners is not None
        pairs.append(BoardPair(left_corners, right_corners))
        status(f'board pair {len(pairs)}/{target} accepted')
    return pairs


def _open_source(cfg: dict[str, Any]) -> tuple[OpenCvCameraSource,
                                               Callable[[], None]]:
    options = pipeline_plan(cfg).capture_options
    capture_cfg = {
        'index': options.index,
        'width': options.width,
        'height': options.height,
        'fps': options.fps,
        'fourcc': options.fourcc,
    }
    try:
        cam, width, height, fps = open_camera(capture_cfg)
    except RuntimeError as exc:
        raise CalibrationError(str(exc)) from exc
    try:
        spec = capture_spec(
            options, width, height,
            negotiated_format=negotiated_fourcc(cam, options.fourcc),
            negotiated_fps=fps)
        return OpenCvCameraSource(cam, spec), cam.release
    except Exception:
        cam.release()
        raise


def _predict_eye_intrinsics(
        predictor: IntrinsicsPredictor, images: Sequence[HostArray],
        image_size: tuple[int, int], eye: str) -> CameraIntrinsics:
    predictions: list[Any] = []
    for index, image in enumerate(images):
        try:
            prediction = predictor.predict(image)
        except Exception as exc:
            raise CalibrationError(
                f'{eye} AnyCalib view {index + 1} failed: {exc}') from exc
        predictions.append(prediction)
    try:
        return median_pinhole_intrinsics(
            predictions, image_size, pixel_corner_origin=True)
    except CalibrationError as exc:
        raise CalibrationError(
            f'{eye} AnyCalib predictions were rejected: {exc}') from exc


def _solve_checkerboard(
        board: BoardSpec, pairs: Sequence[BoardPair],
        image_size: tuple[int, int], holdout: int) -> StereoCalibration:
    training, held_out = split_holdout(pairs, holdout)
    left_fit = estimate_intrinsics(
        board, [pair.left for pair in training], image_size)
    right_fit = estimate_intrinsics(
        board, [pair.right for pair in training], image_size)
    fit = fit_stereo(
        board, training, left_fit.intrinsics, right_fit.intrinsics,
        image_size)
    validation = evaluate_stereo(
        board, held_out, left_fit.intrinsics, right_fit.intrinsics,
        image_size, fit.rotation, fit.translation)
    return StereoCalibration(
        left=left_fit.intrinsics,
        right=right_fit.intrinsics,
        rotation=fit.rotation,
        translation=fit.translation,
        image_size=image_size,
        fit=fit,
        validation=validation,
        fit_pairs=len(training),
        holdout_pairs=len(held_out),
        left_intrinsics_rms=left_fit.rms,
        right_intrinsics_rms=right_fit.rms,
        method='checkerboard')


def _solve_anycalib(
        board: BoardSpec, pairs: Sequence[BoardPair],
        left: CameraIntrinsics, right: CameraIntrinsics,
        image_size: tuple[int, int], holdout: int) -> StereoCalibration:
    training, held_out = split_holdout(pairs, holdout)
    fit = fit_stereo(board, training, left, right, image_size)
    validation = evaluate_stereo(
        board, held_out, left, right, image_size,
        fit.rotation, fit.translation)
    return StereoCalibration(
        left=left,
        right=right,
        rotation=fit.rotation,
        translation=fit.translation,
        image_size=image_size,
        fit=fit,
        validation=validation,
        fit_pairs=len(training),
        holdout_pairs=len(held_out),
        method='anycalib')


def _load_predictor(request: CalibrationRequest) -> IntrinsicsPredictor:
    try:
        from .backends.calibration.anycalib import (AnyCalibPredictor,
                                                    AnyCalibUnavailable)
    except ImportError as exc:
        raise CalibrationError(
            'AnyCalib calibration support is unavailable: '
            f'{exc}') from exc
    try:
        return AnyCalibPredictor(
            model_id=request.model_id, device=request.device)
    except AnyCalibUnavailable as exc:
        raise CalibrationError(str(exc)) from exc


def run_calibration(
        cfg: dict[str, Any], request: CalibrationRequest, *,
        source: StereoSource | None = None,
        view: CalibrationView | None = None,
        predictor: IntrinsicsPredictor | None = None,
        detector: Callable[[HostArray, BoardSpec], Array | None] | None = None,
        status: Callable[[str], None] = print
        ) -> StereoCalibration:
    """Capture and fit a candidate rig using a live stereo preview."""
    detector = detector or detect_checkerboard
    with ExitStack() as stack:
        if source is None:
            source, release = _open_source(cfg)
            stack.callback(release)
        if view is None:
            view = OpenCvCalibrationView()
            stack.callback(view.close)

        image_size = (int(source.spec.eye_width),
                      int(source.spec.eye_height))
        if request.mode == 'anycalib':
            status('AnyCalib: slowly show a few textured natural scenes.')
            scenes = _capture_scene_views(
                source, view, request.views, status)
            status('AnyCalib: predicting per-eye pinhole intrinsics...')
            if predictor is None:
                predictor = _load_predictor(request)
            left = _predict_eye_intrinsics(
                predictor, [left for left, _right in scenes],
                image_size, 'left')
            right = _predict_eye_intrinsics(
                predictor, [right for _left, right in scenes],
                image_size, 'right')
            status(
                'AnyCalib: now show the checkerboard in varied poses for '
                'rotation and metric baseline.')
            pairs = _capture_board_pairs(
                source, view, request.board, request.pairs, detector, status)
            return _solve_anycalib(
                request.board, pairs, left, right, image_size,
                request.holdout_pairs)

        status('Checkerboard: show the board in varied poses in both eyes.')
        pairs = _capture_board_pairs(
            source, view, request.board, request.pairs, detector, status)
        return _solve_checkerboard(
            request.board, pairs, image_size, request.holdout_pairs)


def _report(calibration: StereoCalibration) -> None:
    left = calibration.left
    right = calibration.right
    translation = calibration.translation.reshape(3)
    print(f'Calibration method: {calibration.method}')
    print(f'Per-eye image size: {calibration.image_size[0]}x'
          f'{calibration.image_size[1]}')
    print(f'Left  fx={left.fx:.3f} fy={left.fy:.3f} '
          f'cx={left.cx:.3f} cy={left.cy:.3f}')
    print(f'Right fx={right.fx:.3f} fy={right.fy:.3f} '
          f'cx={right.cx:.3f} cy={right.cy:.3f}')
    if calibration.left_intrinsics_rms is not None:
        print(f'Intrinsic fit RMS: left={calibration.left_intrinsics_rms:.3f} '
              f'px right={calibration.right_intrinsics_rms:.3f} px')
    print(f'Stereo fit RMS: {calibration.fit.rms:.3f} px over '
          f'{calibration.fit_pairs} pairs')
    print(f'Held-out reprojection RMS: '
          f'{calibration.validation.rms:.3f} px over '
          f'{calibration.holdout_pairs} pairs')
    print(f'Held-out vertical mismatch: '
          f'mean={calibration.validation.vertical_mean:.3f} px '
          f'max={calibration.validation.vertical_max:.3f} px')
    print(f'Baseline: {calibration.baseline:.6f} m '
          f'translation=[{translation[0]:.6f}, {translation[1]:.6f}, '
          f'{translation[2]:.6f}] m')
    if (calibration.holdout_pairs and
            calibration.validation.vertical_mean > 1.0):
        print('Warning: held-out epipolar mismatch is above one pixel; '
              'review the board poses and eye sharpness.')
    if calibration.holdout_pairs and calibration.validation.rms > 2.0:
        print('Warning: held-out reprojection error is above two pixels; '
              'consider recapturing the board.')


def write_candidate(cfg: dict[str, Any],
                    calibration: StereoCalibration,
                    request: CalibrationRequest) -> Path:
    config_path = Path(request.config_path).resolve()
    output_path = Path(request.output_path).resolve()
    if output_path == config_path:
        raise CalibrationError(
            'the candidate calibration must be written to a separate config; '
            'choose --output different from --config')
    candidate = copy.deepcopy(cfg)
    existing = candidate.get('calibration')
    if not isinstance(existing, dict):
        existing = {}
    new_calibration = calibration_section(
        calibration,
        zero_disparity=bool(existing.get('zero_disparity', True)),
        alpha=float(existing.get('alpha', 0.0)))
    if 'calibration' in candidate:
        candidate['calibration'] = new_calibration
        build_geometry(
            candidate['calibration'], calibration.image_size[0] * 2,
            calibration.image_size[1])
        save_config(output_path, candidate)
    else:
        # Calibration is stored in a separate calibration.json next to config.
        candidate.pop('calibration', None)
        save_config(output_path, candidate)
        calibration_path = output_path.with_name('calibration.json')
        save_config(calibration_path, new_calibration)
        build_geometry(
            new_calibration, calibration.image_size[0] * 2,
            calibration.image_size[1])
    return output_path


def run_request(cfg: dict[str, Any], request: CalibrationRequest, *,
                source: StereoSource | None = None,
                view: CalibrationView | None = None,
                predictor: IntrinsicsPredictor | None = None,
                detector: Callable[
                    [HostArray, BoardSpec], Array | None] | None = None,
                status: Callable[[str], None] = print) -> StereoCalibration:
    if Path(request.output_path).resolve() == Path(
            request.config_path).resolve():
        raise CalibrationError(
            'the candidate calibration must be written to a separate config; '
            'choose --output different from --config')
    calibration = run_calibration(
        cfg, request, source=source, view=view, predictor=predictor,
        detector=detector, status=status)
    _report(calibration)
    output = write_candidate(cfg, calibration, request)
    print(f'Candidate calibration written to {output}')
    print('Review it before replacing the active config.')
    return calibration


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError('must be an integer') from None
    if parsed <= 0:
        raise argparse.ArgumentTypeError('must be positive')
    return parsed


def _nonnegative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError('must be an integer') from None
    if parsed < 0:
        raise argparse.ArgumentTypeError('must not be negative')
    return parsed


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError('must be a number') from None
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError('must be positive')
    return parsed


def _default_output(config_path: Path) -> Path:
    return config_path.with_name(
        f'{config_path.stem}.calibrated{config_path.suffix or ".json"}')


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        'mode', choices=('checkerboard', 'anycalib'),
        help='intrinsics estimator: classic checkerboard or AnyCalib')
    parser.add_argument(
        '--config', default=argparse.SUPPRESS,
        help='configuration file to use; the candidate is never written here')
    parser.add_argument(
        '--output', default=None,
        help=('candidate config path (default: '
              '<config stem>.calibrated.json)'))
    parser.add_argument(
        '--columns', '--cols', '--board-columns', '--board-cols',
        '--inner-columns', '--inner-cols', '--board-inner-cols',
        dest='columns', type=_positive_int, required=True,
        help='checkerboard inner-corner columns (printed squares minus one)')
    parser.add_argument(
        '--rows', '--board-rows', '--inner-rows', '--board-inner-rows',
        dest='rows', type=_positive_int, required=True,
        help='checkerboard inner-corner rows (printed squares minus one)')
    parser.add_argument(
        '--square-size', '--square-width', '--square',
        '--square-size-m', '--square-width-m',
        dest='square_size', type=_positive_float, required=True,
        help='checkerboard square width in metres')
    parser.add_argument(
        '--pairs', type=_positive_int, default=DEFAULT_PAIRS,
        help=f'accepted synchronized board pairs (default: {DEFAULT_PAIRS})')
    parser.add_argument(
        '--views', type=_positive_int, default=DEFAULT_VIEWS,
        help=('AnyCalib natural-scene views per eye '
              f'(default: {DEFAULT_VIEWS})'))
    parser.add_argument(
        '--holdout', type=_nonnegative_int, default=None,
        help=('board pairs held out from the stereo solve '
              '(default: about one fifth)'))
    parser.add_argument(
        '--model-id', default=DEFAULT_MODEL_ID,
        help=f'AnyCalib model id (default: {DEFAULT_MODEL_ID})')
    parser.add_argument(
        '--device', default=None,
        help='AnyCalib device such as cuda:0 or cpu (default: auto)')


def request_from_args(args: argparse.Namespace) -> CalibrationRequest:
    config_path = Path(getattr(args, 'config', 'config.json'))
    output = (Path(args.output) if args.output is not None
              else _default_output(config_path))
    return CalibrationRequest(
        mode=str(args.mode),
        board=BoardSpec(int(args.columns), int(args.rows),
                        float(args.square_size)),
        config_path=config_path,
        output_path=output,
        pairs=int(args.pairs),
        views=int(args.views),
        holdout=None if args.holdout is None else int(args.holdout),
        model_id=str(args.model_id),
        device=None if args.device is None else str(args.device))


def run_from_args(cfg: dict[str, Any], args: argparse.Namespace, *,
                  source: StereoSource | None = None,
                  view: CalibrationView | None = None,
                  predictor: IntrinsicsPredictor | None = None,
                  detector: Callable[
                      [HostArray, BoardSpec], Array | None] | None = None,
                  status: Callable[[str], None] = print
                  ) -> StereoCalibration:
    return run_request(
        cfg, request_from_args(args), source=source, view=view,
        predictor=predictor, detector=detector, status=status)
