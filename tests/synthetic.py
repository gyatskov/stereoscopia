from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

FRAME_WIDTH = 320
FRAME_HEIGHT = 240
CAPTURE_WIDTH = FRAME_WIDTH * 2
NUM_DISPARITIES = 64
BLOCK_SIZE = 7
TEXTURE_PADDING = 8

DATA_DIR = Path(__file__).resolve().parent / 'data'
GROUNDTRUTH_DIR = Path(__file__).resolve().parent / 'groundtruth'

SCENARIOS = ('baseline', 'downsample_upsample', 'effects')
RECTIFY_GROUNDTRUTH = 'rectify_distorted'

IDEAL_CALIBRATION: dict[str, Any] = {
    'image_size': [FRAME_WIDTH, FRAME_HEIGHT],
    'left': {
        'fx': 300.0, 'fy': 300.0, 'cx': 159.5, 'cy': 119.5,
        'distortion': [0.0, 0.0, 0.0, 0.0, 0.0],
    },
    'right': {
        'fx': 300.0, 'fy': 300.0, 'cx': 159.5, 'cy': 119.5,
        'distortion': [0.0, 0.0, 0.0, 0.0, 0.0],
    },
    'rotation': [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    'baseline': 0.06,
    'zero_disparity': True,
    'alpha': 0,
}

DISTORTED_CALIBRATION: dict[str, Any] = {
    'image_size': [FRAME_WIDTH, FRAME_HEIGHT],
    'left': {
        'fx': 318.0, 'fy': 321.0, 'cx': 157.5, 'cy': 123.0,
        'distortion': [-0.12, 0.08, 0.0015, -0.001, 0.0],
    },
    'right': {
        'fx': 312.0, 'fy': 316.0, 'cx': 161.0, 'cy': 117.5,
        'distortion': [-0.09, 0.05, -0.001, 0.0015, 0.0],
    },
    'rotation': [
        [0.9998, 0.0, 0.02],
        [0.0, 0.9999, -0.01],
        [-0.02, 0.01, 0.9997],
    ],
    'baseline': 0.06,
    'zero_disparity': True,
    'alpha': 0,
}

VIEWER_CONFIG: dict[str, Any] = {
    'stride': 4,
    'point_size': 2,
    'max_depth': 5.0,
    'camera_distance': 3.0,
    'min_distance': 0.1,
    'fov_deg': 60.0,
    'rotate_speed': 0.01,
    'zoom_step': 0.1,
    'background': [0, 0, 0],
    'show_help': True,
}


def synthetic_pair() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261101)
    texture_width = FRAME_WIDTH + NUM_DISPARITIES + TEXTURE_PADDING
    low_width = texture_width // 6 + 2
    low = rng.integers(
        0, 256, (FRAME_HEIGHT // 6 + 2, low_width), dtype=np.uint8)
    base = cv2.resize(
        low, (texture_width, FRAME_HEIGHT),
        interpolation=cv2.INTER_CUBIC).astype(np.float32)
    rows, columns = np.mgrid[0:FRAME_HEIGHT, 0:texture_width]
    waves = (40.0 * np.sin(columns * 0.15) +
             40.0 * np.sin(rows * 0.10)).astype(np.float32)
    noise = rng.normal(
        0.0, 8.0, (FRAME_HEIGHT, texture_width)).astype(np.float32)
    texture = np.clip(
        0.5 * base + 0.5 * (127.0 + waves) + noise, 0.0, 255.0).astype(
            np.uint8)

    disparity = np.full((FRAME_HEIGHT, FRAME_WIDTH), 6, dtype=np.intp)
    disparity[40:110, 40:150] = 14
    disparity[110:200, 180:290] = 22
    disparity[160:225, 60:140] = 10

    grid_rows = np.arange(FRAME_HEIGHT)[:, None]
    grid_columns = np.arange(FRAME_WIDTH)[None, :]
    left = texture[:, :FRAME_WIDTH].copy()
    right = texture[grid_rows, grid_columns + disparity]
    return left, right


FLAT_WALL_DISPARITY = 100


def flat_wall_pair() -> tuple[np.ndarray, np.ndarray]:
    base = load_saved_frames()[0]
    if base.ndim == 3:
        base = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    texture = cv2.copyMakeBorder(
        base, 0, 0, 0, FLAT_WALL_DISPARITY + 80, cv2.BORDER_REFLECT)
    texture = 128.0 + (texture.astype(np.float32) - 128.0) * 0.45
    columns = np.arange(texture.shape[1])[None, :]
    rows = np.arange(FRAME_HEIGHT)[:, None]
    left = texture[:, :FRAME_WIDTH].copy()
    right = texture[:, FLAT_WALL_DISPARITY:
                    FLAT_WALL_DISPARITY + FRAME_WIDTH].copy()
    left = (left * (1.0 + 0.10 * np.sin(columns[:, :FRAME_WIDTH] * 0.012)) +
            8.0 * np.sin(rows * 0.02))
    right = (right * (1.0 - 0.10 * np.cos(
        columns[:, FLAT_WALL_DISPARITY:
                FLAT_WALL_DISPARITY + FRAME_WIDTH] * 0.011)) +
        6.0 * np.cos(rows * 0.017) + 10.0)
    rng = np.random.default_rng(20261125)
    left += rng.normal(0.0, 1.5, left.shape)
    right += rng.normal(0.0, 1.5, right.shape)
    left = np.clip(left, 0.0, 255.0).astype(np.uint8)
    right = np.clip(right, 0.0, 255.0).astype(np.uint8)
    _, encoded_left = cv2.imencode(
        '.jpg', left, [cv2.IMWRITE_JPEG_QUALITY, 55])
    _, encoded_right = cv2.imencode(
        '.jpg', right, [cv2.IMWRITE_JPEG_QUALITY, 55])
    left = cv2.imdecode(encoded_left, cv2.IMREAD_GRAYSCALE)
    right = cv2.imdecode(encoded_right, cv2.IMREAD_GRAYSCALE)
    if left is None or right is None:
        raise RuntimeError('could not decode flat wall pair')
    return (cv2.cvtColor(left, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(right, cv2.COLOR_GRAY2BGR))


def load_saved_frames() -> tuple[np.ndarray, np.ndarray]:
    left = cv2.imread(
        str(DATA_DIR / 'left.png'), cv2.IMREAD_UNCHANGED)
    right = cv2.imread(
        str(DATA_DIR / 'right.png'), cv2.IMREAD_UNCHANGED)
    if left is None or right is None:
        raise FileNotFoundError(
            'missing synthetic frames; run `make test-update` first')
    return left, right


def disparity_stage() -> dict[str, Any]:
    return {
        'window': 'disparity',
        'display': 'heatmap',
        'min_disparity': 0,
        'num_disparities': NUM_DISPARITIES,
        'block_size': BLOCK_SIZE,
        'uniqueness_ratio': 10,
        'speckle_window_size': 100,
        'speckle_range': 2,
        'disp12_max_diff': 1,
    }


def denoising_stage() -> dict[str, Any]:
    return {
        'enabled': True,
        'h': 3.0,
        'h_color': 3.0,
        'template_window_size': 7,
        'search_window_size': 21,
    }


def scenario_pipeline(scenario: str) -> list[dict[str, Any]]:
    capture = {
        'capture': {
            'index': 0,
            'width': CAPTURE_WIDTH,
            'height': FRAME_HEIGHT,
            'fps': 30,
            'fourcc': 'YUYV',
        },
    }
    disparity = {'disparity': disparity_stage()}
    depth = {
        'depth': {
            'window': 'depth',
            'mode': 'image',
            'display': 'grayscale',
            'max_depth': 5.0,
        },
    }
    if scenario == 'baseline':
        return [capture, disparity, depth]
    if scenario == 'downsample_upsample':
        return [
            capture,
            {'downsample': {'enabled': True, 'scale': 0.5}},
            disparity,
            {'upsample': {'enabled': True}},
            depth,
        ]
    if scenario == 'effects':
        return [
            capture,
            {'denoising': denoising_stage()},
            {'median_blur': {'enabled': True, 'ksize': 5}},
            disparity,
            {'denoising': denoising_stage()},
            {'morph_close': {
                'enabled': True, 'kernel_size': 5, 'iterations': 1}},
            {'roi': {
                'enabled': True,
                'top': 8,
                'left': 8,
                'right': 8,
                'bottom': 8,
            }},
            depth,
        ]
    raise ValueError(f'unknown test scenario: {scenario}')


def scenario_config(
        scenario: str,
        calibration: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        'backend': {'name': 'opencv_cpu'},
        'pipeline': scenario_pipeline(scenario),
        'display': {'width': CAPTURE_WIDTH, 'height': FRAME_HEIGHT},
        'viewer_3d': VIEWER_CONFIG,
        'calibration': calibration or IDEAL_CALIBRATION,
    }


def groundtruth_dir(name: str) -> Path:
    return GROUNDTRUTH_DIR / name
