"""Backend-neutral filter geometry helpers."""

from __future__ import annotations

import math

import numpy as np


def ellipse_footprint(size: int) -> np.ndarray:
    """Return the OpenCV ``MORPH_ELLIPSE`` footprint for a square element.

    OpenCV builds the element row by row and uses
    ``round(radius * sqrt(1 - (dy / radius) ** 2))`` as the horizontal
    half-width. The CPU backend calls ``cv2.getStructuringElement`` directly;
    GPU backends use this helper so the footprint matches the CPU reference.
    """

    if size <= 0:
        raise ValueError('structuring element size must be positive')
    radius = size // 2
    footprint = np.zeros((size, size), dtype=bool)
    inv_r2 = 1.0 / (radius * radius) if radius else 0.0
    for row in range(size):
        dy = row - radius
        if abs(dy) > radius:
            continue
        dx = int(round(radius * math.sqrt(
            (radius * radius - dy * dy) * inv_r2)))
        start = max(radius - dx, 0)
        stop = min(radius + dx + 1, size)
        footprint[row, start:stop] = True
    return footprint
