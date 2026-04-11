"""Opt-in Middlebury 2021 regression across every available compute backend.

This lane downloads real rectified stereo scenes (image pair, calibration and
ground-truth disparity) into a local cache and runs each system-available
backend through its dedicated ``config.test.<backend>.json`` using the
Middlebury-provided calibration. It is excluded from the default and hardware
lanes and only runs when explicitly requested:

    STEREOSCOPIA_MIDDLEBURY=1 uv run poe test-middlebury

Environment knobs:
    STEREOSCOPIA_MIDDLEBURY_SCENES   comma-separated scene list (default: artroom1)
    STEREOSCOPIA_MIDDLEBURY_CACHE    cache directory (default: ~/.cache/stereoscopia/middlebury2021)
    STEREOSCOPIA_MIDDLEBURY_MAX_BAD3 / _MIN_SSIM / _MIN_OVERLAP   regression floors
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stereoscopia.backends import backend_classes, create_backend
from stereoscopia.config import (compile_backend_options, load_config,
                                 pipeline_plan)
from stereoscopia.contracts import (Buffer, BufferRole, FrameGeometry,
                                    StereoPair)
from stereoscopia.pipeline import Pipeline

from . import middlebury
from .ssim import structural_similarity
from .test_accelerator_backends import ensure_local_s2m2_checkpoint

pytestmark = [pytest.mark.hardware, pytest.mark.middlebury]

_ROOT = Path(__file__).resolve().parent.parent


def _config_path(name: str) -> Path:
    return _ROOT / f'config.test.{name}.json'


def _available_backends() -> list[str]:
    names: list[str] = []
    for provider in backend_classes():
        if not provider.capabilities.compute:
            continue
        if not _config_path(provider.name).is_file():
            continue
        if not provider.is_available():
            continue
        names.append(provider.name)
    return names


def _prepare_config(name: str, calib: middlebury.MiddleburyCalib) -> dict[str, Any]:
    cfg = load_config(_config_path(name))
    for stage in cfg['pipeline']:
        if 'capture' in stage:
            stage['capture']['width'] = calib.width * 2
            stage['capture']['height'] = calib.height
        elif 'disparity' in stage:
            stage['disparity']['min_disparity'] = 0
            stage['disparity']['num_disparities'] = (
                middlebury.adapt_num_disparities(name, calib.ndisp))
    if name == 'pytorch_s2m2':
        ensure_local_s2m2_checkpoint(cfg)
    return cfg


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw else default


@pytest.mark.parametrize('scene', middlebury.requested_scenes())
@pytest.mark.parametrize('backend_name', _available_backends())
def test_middlebury_disparity_regression(backend_name: str, scene: str) -> None:
    if not middlebury.enabled():
        pytest.skip(
            'Middlebury regression is opt-in; set STEREOSCOPIA_MIDDLEBURY=1 '
            'to download the dataset and run it')
    try:
        data = middlebury.load_scene(scene)
    except Exception as exc:  # network/IO failures keep the lane optional
        pytest.skip(f'Middlebury scene {scene!r} unavailable: {exc}')

    calib = data.calib
    cfg = _prepare_config(backend_name, calib)
    plan = pipeline_plan(cfg)
    geometry = middlebury.geometry_for(calib)
    options = compile_backend_options(cfg, backend_name)
    backend = create_backend(backend_name, plan, geometry, options)
    try:
        pair = StereoPair(
            Buffer.host(data.left, BufferRole.RAW_EYE),
            Buffer.host(data.right, BufferRole.RAW_EYE),
            FrameGeometry.identity(calib.width, calib.height))
        result = Pipeline(plan, backend, geometry).run(pair)
        predicted = np.asarray(
            backend.export_host(result.disparity.data), dtype=np.float64)
    finally:
        backend.close()

    truth = np.asarray(data.disparity, dtype=np.float64)
    assert predicted.shape == truth.shape
    assert np.isfinite(predicted).any()

    truth_valid = np.isfinite(truth) & (truth > 0)
    assert truth_valid.any(), 'ground truth has no valid disparity'
    predicted_valid = np.isfinite(predicted) & (predicted > 0)
    both = truth_valid & predicted_valid
    overlap = float(both.sum()) / float(truth_valid.sum())

    error = np.abs(predicted - truth)
    bad3 = float((error[both] > 3.0).mean()) if both.any() else 1.0
    if both.any():
        ssim = structural_similarity(
            np.where(both, truth, 0.0), np.where(both, predicted, 0.0),
            float(calib.ndisp), mask=both)
    else:
        ssim = 0.0

    print(f'[middlebury {scene} {backend_name}] '
          f'overlap={overlap:.3f} bad3={bad3:.3f} ssim={ssim:.3f} '
          f'ndisp={calib.ndisp}')

    min_overlap = _float_env('STEREOSCOPIA_MIDDLEBURY_MIN_OVERLAP', 0.05)
    max_bad3 = _float_env('STEREOSCOPIA_MIDDLEBURY_MAX_BAD3', 0.70)
    min_ssim = _float_env('STEREOSCOPIA_MIDDLEBURY_MIN_SSIM', 0.20)
    assert overlap >= min_overlap, (
        f'{backend_name} on {scene}: valid overlap {overlap:.3f} '
        f'< {min_overlap:.3f}')
    assert bad3 <= max_bad3, (
        f'{backend_name} on {scene}: bad3 {bad3:.3f} > {max_bad3:.3f}')
    assert ssim >= min_ssim, (
        f'{backend_name} on {scene}: SSIM {ssim:.3f} < {min_ssim:.3f}')
