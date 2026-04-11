"""Lazy AnyCalib adapter for per-eye pinhole intrinsics.

The third-party package and its weights are imported/downloaded only when
:class:`AnyCalibPredictor` is instantiated.  Nothing in the application needs
AnyCalib unless the user explicitly selects the ``anycalib`` calibration mode.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from ...contracts import Array, HostArray

__all__ = ['AnyCalibPredictionError', 'AnyCalibPredictor',
           'AnyCalibUnavailable']


class AnyCalibUnavailable(RuntimeError):
    """AnyCalib is not installed or cannot be loaded."""


class AnyCalibPredictionError(RuntimeError):
    """AnyCalib produced an unusable intrinsics prediction."""


class AnyCalibPredictor:
    """Thin synchronous wrapper around AnyCalib's pinhole predictor."""

    def __init__(self, model_id: str = 'anycalib_pinhole',
                 device: str | None = None) -> None:
        try:
            import torch
            from anycalib import AnyCalib
        except Exception as exc:
            raise AnyCalibUnavailable(
                'AnyCalib is not installed; install the optional '
                'calibration dependencies with '
                '`uv pip install -e ".[anycalib]"`') from exc

        self._torch = torch
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        try:
            self.model = AnyCalib(model_id=model_id).to(self.device).eval()
        except Exception as exc:
            raise AnyCalibUnavailable(
                f'could not load AnyCalib model {model_id!r}: {exc}') from exc

    def predict(self, image: HostArray) -> Array:
        """Predict ``fx, fy, cx, cy`` for one BGR or grayscale image."""
        array = np.asarray(image)
        if array.ndim == 2:
            rgb = cv2.cvtColor(array, cv2.COLOR_GRAY2RGB)
        elif array.ndim == 3 and array.shape[2] == 3:
            rgb = cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
        else:
            raise AnyCalibPredictionError(
                f'unsupported AnyCalib input shape: {array.shape}')
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)

        tensor = self._torch.as_tensor(
            np.ascontiguousarray(rgb), dtype=self._torch.float32,
            device=self.device).permute(2, 0, 1) / 255.0
        try:
            output: dict[str, Any] = self.model.predict(
                tensor, cam_id='pinhole')
        except Exception as exc:
            raise AnyCalibPredictionError(
                f'AnyCalib prediction failed: {exc}') from exc

        success = output.get('success')
        if success is not None:
            try:
                successful = bool(
                    self._torch.as_tensor(success).all().item())
            except (TypeError, ValueError, RuntimeError) as exc:
                raise AnyCalibPredictionError(
                    'AnyCalib returned an invalid success flag') from exc
            if not successful:
                raise AnyCalibPredictionError(
                    'AnyCalib reported an unsuccessful prediction')

        intrinsics = output.get('intrinsics')
        if intrinsics is None:
            raise AnyCalibPredictionError(
                'AnyCalib returned no intrinsics')
        values = self._torch.as_tensor(intrinsics).detach().cpu().numpy()
        return np.asarray(values, dtype=np.float64).reshape(-1)
