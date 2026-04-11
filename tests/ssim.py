from __future__ import annotations

import cv2
import numpy as np

from stereoscopia.arrays import Array


def structural_similarity(reference: Array, candidate: Array,
                          data_range: float,
                          mask: Array | None = None) -> float:
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    if reference.shape != candidate.shape:
        raise ValueError(
            f'SSIM inputs differ in shape: {reference.shape} != '
            f'{candidate.shape}')
    if reference.ndim != 2:
        raise ValueError('SSIM inputs must be two-dimensional')
    if data_range <= 0:
        raise ValueError('SSIM data_range must be positive')
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != reference.shape:
            raise ValueError(
                f'SSIM mask shape {mask.shape} != {reference.shape}')
        if not mask.any():
            raise ValueError('SSIM mask must select at least one pixel')

    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    def filtered(values: np.ndarray) -> np.ndarray:
        return cv2.filter2D(
            values, -1, window, borderType=cv2.BORDER_REFLECT)

    mean_reference = filtered(reference)
    mean_candidate = filtered(candidate)
    variance_reference = (
        filtered(reference * reference) - mean_reference * mean_reference)
    variance_candidate = (
        filtered(candidate * candidate) - mean_candidate * mean_candidate)
    covariance = (
        filtered(reference * candidate) - mean_reference * mean_candidate)

    numerator = ((2.0 * mean_reference * mean_candidate + c1) *
                 (2.0 * covariance + c2))
    denominator = ((mean_reference * mean_reference +
                    mean_candidate * mean_candidate + c1) *
                   (variance_reference + variance_candidate + c2))
    similarity = numerator / denominator
    if mask is not None:
        return float(similarity[mask].mean())
    return float(similarity.mean())
