from __future__ import annotations

from typing import Any

import numpy as np

from stereoscopia.backends import create_backend
from stereoscopia.backends.capture import capture_buffer
from stereoscopia.calibration import build_geometry
from stereoscopia.config import compile_backend_options, pipeline_plan
from stereoscopia.contracts import (Buffer, BufferRole, CapturedFrame,
                                    FrameGeometry, StereoPair)
from stereoscopia.pipeline import Pipeline

from .synthetic import CAPTURE_WIDTH, FRAME_HEIGHT


def build_pipeline(cfg: dict[str, Any],
                   geometry: Any = None) -> tuple[Pipeline, Any]:
    plan = pipeline_plan(cfg)
    geometry = geometry or build_geometry(
        cfg['calibration'], CAPTURE_WIDTH, FRAME_HEIGHT)
    backend = create_backend(
        cfg['backend']['name'], plan, geometry,
        compile_backend_options(cfg))
    return Pipeline(plan, backend, geometry), backend


def stereo_pair(left: np.ndarray, right: np.ndarray) -> StereoPair:
    height, width = left.shape[:2]
    geometry = FrameGeometry.identity(width, height)
    return StereoPair(
        Buffer.host(left, BufferRole.RAW_EYE),
        Buffer.host(right, BufferRole.RAW_EYE),
        geometry)


def run_pair(cfg: dict[str, Any], left: np.ndarray,
             right: np.ndarray) -> Any:
    pipeline, _ = build_pipeline(cfg)
    return pipeline.run(stereo_pair(left, right))


def run_capture(cfg: dict[str, Any], left: np.ndarray,
                right: np.ndarray) -> CapturedFrame:
    frame = np.concatenate((left, right), axis=1)
    spec = capture_spec(CAPTURE_WIDTH, FRAME_HEIGHT)
    return capture_buffer(frame, spec)


def capture_spec(width: int, height: int) -> Any:
    from stereoscopia.contracts import CaptureSpec
    return CaptureSpec(
        width=width, height=height, fps=30.0, fourcc='YUYV',
        layout='side-by-side', eye_width=width // 2,
        eye_height=height, channels=1)
