from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Sequence

import cv2
import numpy as np
import pytest

import stereoscopia.__main__ as main_module
from stereoscopia.backends.capture import capture_buffer
from stereoscopia.calibration import (BoardPair, BoardSpec, CalibrationError,
                                      StereoCalibration,
                                      build_geometry, estimate_intrinsics,
                                      evaluate_stereo, fit_stereo,
                                      median_pinhole_intrinsics,
                                      pinhole_intrinsics, split_holdout)
from stereoscopia.calibration_cli import (CalibrationCancelled,
                                          CalibrationRequest,
                                          detect_checkerboard, run_request,
                                          write_candidate)
from stereoscopia.config import load_config, save_config
from stereoscopia.contracts import CapturedFrame, CaptureSpec
from tests.synthetic import (CAPTURE_WIDTH, FRAME_HEIGHT, IDEAL_CALIBRATION,
                             scenario_config)

BOARD = BoardSpec(9, 6, 0.025)
DATA_DIR = Path(__file__).resolve().parent / 'data'
LEFT_K = np.array([[310.0, 0.0, 158.0],
                   [0.0, 312.0, 121.0],
                   [0.0, 0.0, 1.0]])
RIGHT_K = np.array([[305.0, 0.0, 162.0],
                    [0.0, 307.0, 118.0],
                    [0.0, 0.0, 1.0]])
LEFT_D = np.array([-0.10, 0.05, 0.001, -0.001, 0.0])
RIGHT_D = np.array([-0.08, 0.03, -0.001, 0.001, 0.0])
RIG_ROTATION = cv2.Rodrigues(np.array([0.02, -0.03, 0.01]))[0]
RIG_TRANSLATION = np.array([[-0.06], [0.004], [0.002]])


def synthetic_pairs(count: int = 10,
                   seed: int = 7) -> list[BoardPair]:
    rng = np.random.default_rng(seed)
    object_points = BOARD.object_points().astype(np.float64)
    pairs: list[BoardPair] = []
    for _ in range(count):
        rvec = np.array([
            rng.uniform(-0.4, 0.4),
            rng.uniform(-0.5, 0.5),
            rng.uniform(-0.2, 0.2)])
        tvec = np.array([
            rng.uniform(-0.06, 0.06),
            rng.uniform(-0.04, 0.04),
            rng.uniform(0.4, 0.8)])
        left, _ = cv2.projectPoints(
            object_points, rvec, tvec, LEFT_K, LEFT_D)
        board_rotation, _ = cv2.Rodrigues(rvec)
        right_rotation = RIG_ROTATION @ board_rotation
        right_translation = (
            RIG_ROTATION @ tvec.reshape(3, 1) + RIG_TRANSLATION)
        right_rvec, _ = cv2.Rodrigues(right_rotation)
        right, _ = cv2.projectPoints(
            object_points, right_rvec, right_translation,
            RIGHT_K, RIGHT_D)
        pairs.append(BoardPair(
            left.reshape(-1, 2), right.reshape(-1, 2)))
    return pairs


def solve_synthetic_rig(count: int = 10,
                        holdout: int = 2) -> StereoCalibration:
    pairs = synthetic_pairs(count)
    training, held_out = split_holdout(pairs, holdout)
    left = estimate_intrinsics(
        BOARD, [pair.left for pair in training], (320, 240))
    right = estimate_intrinsics(
        BOARD, [pair.right for pair in training], (320, 240))
    fit = fit_stereo(
        BOARD, training, left.intrinsics, right.intrinsics, (320, 240))
    validation = evaluate_stereo(
        BOARD, held_out, left.intrinsics, right.intrinsics,
        (320, 240), fit.rotation, fit.translation)
    return StereoCalibration(
        left=left.intrinsics,
        right=right.intrinsics,
        rotation=fit.rotation,
        translation=fit.translation,
        image_size=(320, 240),
        fit=fit,
        validation=validation,
        fit_pairs=len(training),
        holdout_pairs=len(held_out),
        left_intrinsics_rms=left.rms,
        right_intrinsics_rms=right.rms)


def test_synthetic_rig_recovers_intrinsics_pose_and_offaxis_baseline() -> None:
    calibration = solve_synthetic_rig()
    assert calibration.left.fx == pytest.approx(LEFT_K[0, 0], abs=0.01)
    assert calibration.left.fy == pytest.approx(LEFT_K[1, 1], abs=0.01)
    assert calibration.left.cx == pytest.approx(LEFT_K[0, 2], abs=0.01)
    assert calibration.right.fx == pytest.approx(RIGHT_K[0, 0], abs=0.01)
    assert calibration.right.cx == pytest.approx(RIGHT_K[0, 2], abs=0.01)
    assert np.allclose(calibration.rotation, RIG_ROTATION, atol=1e-4)
    assert np.allclose(
        calibration.translation, RIG_TRANSLATION, atol=1e-4)
    assert calibration.validation.rms < 0.01
    assert calibration.validation.vertical_max < 0.01


def test_eye_order_incompatible_with_depth_pipeline_is_rejected() -> None:
    pairs = synthetic_pairs()
    swapped = [BoardPair(pair.right, pair.left) for pair in pairs]
    left = estimate_intrinsics(
        BOARD, [pair.left for pair in swapped[:4]], (320, 240))
    right = estimate_intrinsics(
        BOARD, [pair.right for pair in swapped[:4]], (320, 240))
    with pytest.raises(CalibrationError, match='right eye'):
        fit_stereo(
            BOARD, swapped[:4], left.intrinsics, right.intrinsics,
            (320, 240))


def test_pinhole_predictions_convert_principal_point_and_use_median() -> None:
    predictions = [
        [300.0, 301.0, 160.0, 120.0],
        [310.0, 311.0, 162.0, 122.0],
        [320.0, 321.0, 164.0, 124.0],
    ]
    intrinsics = median_pinhole_intrinsics(
        predictions, (320, 240), pixel_corner_origin=True)
    assert intrinsics.fx == pytest.approx(310.0)
    assert intrinsics.fy == pytest.approx(311.0)
    assert intrinsics.cx == pytest.approx(161.5)
    assert intrinsics.cy == pytest.approx(121.5)


@pytest.mark.parametrize('prediction', [
    [np.nan, 300.0, 160.0, 120.0],
    [-300.0, 300.0, 160.0, 120.0],
    [300.0, 300.0, 1e9, 120.0],
    [300.0, 300.0],
])
def test_invalid_pinhole_predictions_are_rejected(
        prediction: Sequence[float]) -> None:
    with pytest.raises(CalibrationError):
        pinhole_intrinsics(
            prediction, (320, 240), pixel_corner_origin=True)


def test_old_and_new_configs_round_trip(tmp_path: Path) -> None:
    old = build_geometry(IDEAL_CALIBRATION, CAPTURE_WIDTH, FRAME_HEIGHT)
    assert old.baseline_m == pytest.approx(0.06)
    old_path = tmp_path / 'old.json'
    save_config(old_path, {})
    calibration_path = old_path.with_name('calibration.json')
    save_config(calibration_path, IDEAL_CALIBRATION)
    old_loaded = load_config(calibration_path)
    assert old_loaded == IDEAL_CALIBRATION
    old_round_trip = build_geometry(
        old_loaded, CAPTURE_WIDTH, FRAME_HEIGHT)
    assert np.allclose(old_round_trip.Q, old.Q)

    translated = dict(IDEAL_CALIBRATION)
    translated.pop('baseline')
    translated['translation'] = [-0.06, 0.0, 0.0]
    same = build_geometry(translated, CAPTURE_WIDTH, FRAME_HEIGHT)
    assert same.baseline_m == pytest.approx(0.06)
    assert np.allclose(same.left_map_x, old.left_map_x)
    assert np.allclose(same.Q, old.Q)

    off_axis = dict(IDEAL_CALIBRATION)
    off_axis['translation'] = [-0.06, 0.003, 0.001]
    path = tmp_path / 'rig.json'
    save_config(path, {})
    calibration_path = path.with_name('calibration.json')
    save_config(calibration_path, off_axis)
    loaded = load_config(calibration_path)
    geometry = build_geometry(loaded, CAPTURE_WIDTH, FRAME_HEIGHT)
    assert geometry.baseline_m == pytest.approx(
        float(np.linalg.norm([-0.06, 0.003, 0.001])))
    assert loaded['translation'] == [-0.06, 0.003, 0.001]

    inverted = dict(IDEAL_CALIBRATION)
    inverted['translation'] = [0.06, 0.0, 0.0]
    with pytest.raises(CalibrationError, match='positive x side'):
        build_geometry(inverted, CAPTURE_WIDTH, FRAME_HEIGHT)


def test_candidate_config_preserves_unrelated_settings(
        tmp_path: Path) -> None:
    calibration = solve_synthetic_rig()
    cfg = scenario_config('baseline')
    cfg['viewer_3d'] = {'stride': 9, 'custom': 'keep-me'}
    cfg['backend'] = {'name': 'opencv_cpu', 'custom': {'keep': True}}
    cfg['calibration'] = dict(IDEAL_CALIBRATION)
    cfg['calibration']['zero_disparity'] = False
    cfg['calibration']['alpha'] = 0.25
    request = CalibrationRequest(
        mode='checkerboard',
        board=BOARD,
        config_path=tmp_path / 'config.json',
        output_path=tmp_path / 'config.calibrated.json',
        holdout=2)

    output = write_candidate(cfg, calibration, request)
    saved = json.loads(output.read_text(encoding='utf-8'))
    assert output != request.config_path
    assert saved['viewer_3d'] == cfg['viewer_3d']
    assert saved['backend'] == cfg['backend']
    assert saved['pipeline'] == cfg['pipeline']
    assert saved['calibration']['zero_disparity'] is False
    assert saved['calibration']['alpha'] == 0.25
    assert saved['calibration']['translation'] == pytest.approx(
        calibration.translation.reshape(3).tolist())
    assert saved['calibration']['baseline'] == pytest.approx(
        calibration.baseline)


def test_candidate_path_must_differ_from_active_config(
        tmp_path: Path) -> None:
    calibration = solve_synthetic_rig()
    path = tmp_path / 'config.json'
    request = CalibrationRequest(
        mode='checkerboard', board=BOARD,
        config_path=path, output_path=path)
    with pytest.raises(CalibrationError, match='separate config'):
        write_candidate(scenario_config('baseline'), calibration, request)


def test_run_request_rejects_same_output_before_opening_camera(
        tmp_path: Path) -> None:
    path = tmp_path / 'config.json'
    request = CalibrationRequest(
        mode='checkerboard', board=BOARD,
        config_path=path, output_path=path)
    with pytest.raises(CalibrationError, match='separate config'):
        run_request(
            scenario_config('baseline'), request,
            source=fake_source(0), view=FakeView([]),
            status=lambda _message: None)


def test_checkerboard_detection_returns_subpixel_corners() -> None:
    cell = 40
    image: np.ndarray = np.full(
        ((BOARD.rows + 2) * cell, (BOARD.columns + 2) * cell),
        255, dtype=np.uint8)
    for row in range(BOARD.rows + 1):
        for column in range(BOARD.columns + 1):
            if (row + column) % 2 == 0:
                image[row * cell:(row + 1) * cell,
                      column * cell:(column + 1) * cell] = 0
    image = cv2.copyMakeBorder(
        image, cell, cell, cell, cell, cv2.BORDER_CONSTANT, value=255)
    corners = detect_checkerboard(image, BOARD)
    assert corners is not None
    assert corners.shape == (BOARD.corner_count, 2)
    assert not np.allclose(corners, np.round(corners))


def test_checkerboard_detection_supports_unbounded_white_fields() -> None:
    cell = 40
    board_image: np.ndarray = np.full(
        ((BOARD.rows + 1) * cell, (BOARD.columns + 1) * cell),
        255, dtype=np.uint8)
    for row in range(BOARD.rows + 1):
        for column in range(BOARD.columns + 1):
            if (row + column) % 2 == 0:
                board_image[row * cell:(row + 1) * cell,
                            column * cell:(column + 1) * cell] = 0

    height, width = board_image.shape
    source = np.array(
        [[0, 0], [width, 0], [width, height], [0, height]],
        dtype=np.float32)
    destination = np.array(
        [[18, 12], [width + 42, 20],
         [width + 30, height + 38], [10, height + 28]],
        dtype=np.float32)
    homography = cv2.getPerspectiveTransform(source, destination)

    rng = np.random.default_rng(1)
    image = cv2.GaussianBlur(board_image, (0, 0), 1.0)
    image = np.clip(
        image.astype(np.int16) + rng.normal(0.0, 30.0, image.shape),
        0, 255).astype(np.uint8)
    image = cv2.warpPerspective(
        image, homography, (width + 60, height + 50), borderValue=255)
    yy, xx = np.mgrid[0:image.shape[0], 0:image.shape[1]]
    gradient = (1.0 + 0.5 * (xx / image.shape[1] - 0.5) +
                0.5 * (yy / image.shape[0] - 0.5))
    image = np.clip(
        image.astype(np.float32) * gradient, 0, 255).astype(np.uint8)

    corners = detect_checkerboard(image, BOARD)
    assert corners is not None
    assert corners.shape == (BOARD.corner_count, 2)
    expected = np.array(
        [[(column + 1) * cell, (row + 1) * cell]
         for row in range(BOARD.rows)
         for column in range(BOARD.columns)],
        dtype=np.float32).reshape(-1, 1, 2)
    expected = (
        cv2.perspectiveTransform(expected, homography).reshape(-1, 2) - 0.5)
    assert np.max(np.abs(corners - expected)) < 1.0
    assert not np.allclose(corners, np.round(corners))


def test_checkerboard_detection_finds_saved_nine_by_seven_square_board(
        ) -> None:
    square_columns = 9
    square_rows = 7
    board = BoardSpec(
        square_columns - 1, square_rows - 1, 0.024)
    for name in ('checkerboard_9x7_squares_left.png',
                 'checkerboard_9x7_squares_right.png'):
        image = cv2.imread(str(DATA_DIR / name))
        assert image is not None
        corners = detect_checkerboard(image, board)
        assert corners is not None
        assert corners.shape == (board.corner_count, 2)
        assert np.isfinite(corners).all()
        assert np.ptp(corners[:, 0]) > 100.0
        assert np.ptp(corners[:, 1]) > 100.0
        assert not np.allclose(corners, np.round(corners))


class FakeSource:
    def __init__(self, spec: CaptureSpec,
                 frames: Sequence[CapturedFrame]) -> None:
        self.spec = spec
        self._frames: Iterator[CapturedFrame] = iter(frames)

    def read(self) -> CapturedFrame | None:
        return next(self._frames, None)


class FakeView:
    def __init__(self, keys: Sequence[int]) -> None:
        self.keys = iter(keys)
        self.frames: list[tuple[np.ndarray, np.ndarray]] = []

    def show(self, left: np.ndarray, right: np.ndarray, *, status: str,
             left_corners: np.ndarray | None = None,
             right_corners: np.ndarray | None = None) -> None:
        self.frames.append((left, right))

    def poll(self) -> int | None:
        return next(self.keys, None)

    def close(self) -> None:
        pass


def fake_source(frames: int = 20) -> FakeSource:
    spec = CaptureSpec(
        width=CAPTURE_WIDTH, height=FRAME_HEIGHT, fps=30.0, fourcc='YUYV',
        layout='side-by-side', eye_width=CAPTURE_WIDTH // 2,
        eye_height=FRAME_HEIGHT, channels=1)
    images = [
        capture_buffer(
            np.zeros((FRAME_HEIGHT, CAPTURE_WIDTH), dtype=np.uint8), spec)
        for _ in range(frames)]
    return FakeSource(spec, images)


def patterned_source(frames: int = 8) -> FakeSource:
    spec = CaptureSpec(
        width=CAPTURE_WIDTH, height=FRAME_HEIGHT, fps=30.0, fourcc='YUYV',
        layout='side-by-side', eye_width=CAPTURE_WIDTH // 2,
        eye_height=FRAME_HEIGHT, channels=1)
    image = np.zeros((FRAME_HEIGHT, CAPTURE_WIDTH), dtype=np.uint8)
    image[:, :CAPTURE_WIDTH // 2] = 40
    image[:, CAPTURE_WIDTH // 2:] = 210
    images = [capture_buffer(image.copy(), spec) for _ in range(frames)]
    return FakeSource(spec, images)


def test_escape_cancels_without_writing_candidate(tmp_path: Path) -> None:
    output = tmp_path / 'config.calibrated.json'
    request = CalibrationRequest(
        mode='checkerboard', board=BOARD,
        config_path=tmp_path / 'config.json', output_path=output)
    with pytest.raises(CalibrationCancelled):
        run_request(
            scenario_config('baseline'), request,
            source=fake_source(1), view=FakeView([27]),
            status=lambda _message: None)
    assert not output.exists()


def test_anycalib_invalid_predictions_write_no_candidate(
        tmp_path: Path) -> None:
    output = tmp_path / 'config.calibrated.json'
    request = CalibrationRequest(
        mode='anycalib', board=BOARD,
        config_path=tmp_path / 'config.json', output_path=output,
        views=3)
    view = FakeView([ord(' '), ord(' '), ord(' ')])

    class InvalidPredictor:
        def predict(self, image: np.ndarray) -> np.ndarray:
            return np.array([np.nan, 300.0, 160.0, 120.0])

    with pytest.raises(CalibrationError, match='AnyCalib predictions'):
        run_request(
            scenario_config('baseline'), request,
            source=fake_source(3), view=view,
            predictor=InvalidPredictor(),
            status=lambda _message: None)
    assert not output.exists()


def test_checkerboard_workflow_uses_detected_pairs_and_writes_candidate(
        tmp_path: Path) -> None:
    pairs = synthetic_pairs(5, seed=11)
    detections: list[np.ndarray] = []
    for pair in pairs:
        detections.extend((pair.left, pair.right))

    def detector(_image: np.ndarray, _board: BoardSpec) -> np.ndarray | None:
        return detections.pop(0) if detections else None

    output = tmp_path / 'config.calibrated.json'
    request = CalibrationRequest(
        mode='checkerboard', board=BOARD,
        config_path=tmp_path / 'config.json', output_path=output,
        pairs=4, holdout=1)
    calibration = run_request(
        scenario_config('baseline'), request,
        source=fake_source(4), view=FakeView([ord(' ')] * 4),
        detector=detector, status=lambda _message: None)

    saved = json.loads(output.read_text(encoding='utf-8'))
    assert calibration.method == 'checkerboard'
    assert calibration.holdout_pairs == 1
    assert saved['calibration']['image_size'] == [320, 240]
    assert saved['calibration']['translation'] == pytest.approx(
        calibration.translation.reshape(3).tolist())
    assert len(saved['calibration']['left']['distortion']) == 5


def test_s_key_saves_current_raw_input_images(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    pairs = synthetic_pairs(8, seed=11)
    detections: list[np.ndarray] = []
    for pair in pairs:
        detections.extend((pair.left, pair.right))

    def detector(_image: np.ndarray, _board: BoardSpec) -> np.ndarray | None:
        return detections.pop(0) if detections else None

    request = CalibrationRequest(
        mode='checkerboard', board=BOARD,
        config_path=tmp_path / 'config.json',
        output_path=tmp_path / 'config.calibrated.json',
        pairs=4, holdout=1)
    run_request(
        scenario_config('baseline'), request,
        source=patterned_source(8),
        view=FakeView([ord('s'), ord(' ')] * 4),
        detector=detector, status=lambda _message: None)

    left_files = sorted(tmp_path.glob('L_*.jpg'))
    assert len(left_files) == 4
    for left_path in left_files:
        right_path = left_path.with_name(f'R_{left_path.name[2:]}')
        assert right_path.exists()
        left_image = cv2.imread(str(left_path), cv2.IMREAD_GRAYSCALE)
        right_image = cv2.imread(str(right_path), cv2.IMREAD_GRAYSCALE)
        assert left_image is not None
        assert right_image is not None
        assert left_image.shape == (FRAME_HEIGHT, CAPTURE_WIDTH // 2)
        assert float(left_image.mean()) < 80.0
        assert float(right_image.mean()) > 160.0


def test_calibration_command_dispatches_before_backend_selection(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    selected: list[str] = []
    calls: list[tuple[dict[str, Any], Any]] = []
    cfg = scenario_config('baseline')
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(cfg), encoding='utf-8')

    def resolve(_cfg: dict[str, Any], override: str | None) -> str:
        selected.append(str(override))
        return 'fake'

    def fake_run_from_args(cfg_arg: dict[str, Any],
                           args: Any) -> None:
        calls.append((cfg_arg, args))

    monkeypatch.setattr(main_module, '_resolve_backend', resolve)
    monkeypatch.setattr(main_module, 'run_from_args', fake_run_from_args)

    code = main_module.main([
        'calibrate', 'checkerboard', '--config', str(path),
        '--columns', '9', '--rows', '6', '--square-size', '0.025'])

    assert code == 0
    assert calls and calls[0][0] == cfg
    assert selected == []
