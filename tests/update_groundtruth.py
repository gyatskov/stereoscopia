from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from stereoscopia.calibration import build_geometry

from .runtime import build_pipeline, run_pair, stereo_pair
from .synthetic import (CAPTURE_WIDTH, DATA_DIR, DISTORTED_CALIBRATION,
                        FRAME_HEIGHT, GROUNDTRUTH_DIR, RECTIFY_GROUNDTRUTH,
                        SCENARIOS, groundtruth_dir, scenario_config,
                        synthetic_pair)


def save_array(path: Path, value: np.ndarray) -> None:
    np.save(path, np.ascontiguousarray(value))


def save_pipeline_groundtruth(
        left: np.ndarray, right: np.ndarray) -> None:
    for scenario in SCENARIOS:
        cfg = scenario_config(scenario)
        pipeline, backend = build_pipeline(cfg)
        result = pipeline.run(stereo_pair(left, right))
        geometry = build_geometry(
            cfg['calibration'], CAPTURE_WIDTH, FRAME_HEIGHT)
        points = backend.reproject(result.disparity, geometry)
        output = groundtruth_dir(scenario)
        output.mkdir(parents=True, exist_ok=True)
        save_array(output / 'left_rect.npy', result.left_rect.data)
        save_array(output / 'disparity.npy', result.disparity.data.data)
        save_array(output / 'points.npy', points.data.data)
        print(f'wrote {output}')


def save_rectification_groundtruth(
        left: np.ndarray, right: np.ndarray) -> None:
    cfg = scenario_config(
        'baseline', calibration=DISTORTED_CALIBRATION)
    _, backend = build_pipeline(cfg)
    rectified = backend.rectify(stereo_pair(left, right))
    output = GROUNDTRUTH_DIR / RECTIFY_GROUNDTRUTH
    output.mkdir(parents=True, exist_ok=True)
    save_array(output / 'left_rect.npy', rectified.left.data)
    save_array(output / 'right_rect.npy', rectified.right.data)
    print(f'wrote {output}')


def main() -> None:
    left, right = synthetic_pair()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(DATA_DIR / 'left.png'), left):
        raise RuntimeError(f'could not write {DATA_DIR / "left.png"}')
    if not cv2.imwrite(str(DATA_DIR / 'right.png'), right):
        raise RuntimeError(f'could not write {DATA_DIR / "right.png"}')
    print(f'wrote {DATA_DIR / "left.png"}')
    print(f'wrote {DATA_DIR / "right.png"}')
    save_pipeline_groundtruth(left, right)
    save_rectification_groundtruth(left, right)


if __name__ == '__main__':
    main()
