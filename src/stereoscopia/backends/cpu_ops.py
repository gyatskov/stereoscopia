"""CPU implementations of pipeline filter primitives."""

from __future__ import annotations

import warnings

import cv2
import numpy as np

from ..contracts import (DenoiseOptions, HostArray, MedianBlurOptions,
                         MorphCloseOptions, TemporalOptions)


class CpuDenoiser:
    def __init__(self, options: DenoiseOptions):
        self.options = options

    @property
    def enabled(self) -> bool:
        return self.options.enabled

    def apply(self, frame: HostArray) -> HostArray:
        options = self.options
        if not options.enabled:
            return frame
        if frame.ndim == 2:
            if np.issubdtype(frame.dtype, np.floating):
                finite = np.isfinite(frame)
                if not finite.any():
                    return frame
                minimum = float(frame[finite].min())
                maximum = float(frame[finite].max())
                if maximum <= minimum:
                    return frame
                scaled = np.zeros(frame.shape, dtype=np.uint8)
                scaled[finite] = np.clip(
                    (frame[finite] - minimum) *
                    (255.0 / (maximum - minimum)), 0, 255).astype(np.uint8)
                filtered = cv2.fastNlMeansDenoising(
                    scaled, None, options.h, options.template_window_size,
                    options.search_window_size)
                result = frame.copy()
                result[finite] = (
                    filtered[finite].astype(np.float32) *
                    ((maximum - minimum) / 255.0) + minimum)
                return result
            return cv2.fastNlMeansDenoising(
                frame, None, options.h, options.template_window_size,
                options.search_window_size)
        return cv2.fastNlMeansDenoisingColored(
            frame, None, options.h, options.h_color,
            options.template_window_size, options.search_window_size)


def median_blur(image: HostArray, options: MedianBlurOptions) -> HostArray:
    if not options.enabled:
        return image
    size = options.ksize
    if image.dtype == np.uint8 or (
            np.issubdtype(image.dtype, np.floating) and size <= 5):
        return cv2.medianBlur(image, size)
    if image.ndim != 2:
        raise ValueError('float median_blur requires a single-channel image')
    radius = size // 2
    padded = cv2.copyMakeBorder(
        image, radius, radius, radius, radius, cv2.BORDER_REPLICATE)
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, (size, size))
    return np.median(windows, axis=(-2, -1)).astype(image.dtype)


def morph_close(image: HostArray,
                options: MorphCloseOptions) -> HostArray:
    if not options.enabled:
        return image
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (options.kernel_size, options.kernel_size))
    return cv2.morphologyEx(
        image, cv2.MORPH_CLOSE, kernel, iterations=options.iterations)


class TemporalFilter:
    def __init__(self, options: TemporalOptions, shape: tuple[int, ...],
                 geometry_signature: tuple[int, int, bytes] | None = None):
        self.options = options
        self.shape = shape
        self.geometry_signature = geometry_signature
        self.prev: HostArray | None = None
        self.history: list[HostArray] = []

    def apply(
            self, disp: HostArray,
            geometry_signature: tuple[int, int, bytes] | None = None
            ) -> HostArray:
        if disp.shape != self.shape or (
                geometry_signature is not None and
                geometry_signature != self.geometry_signature):
            self.prev = None
            self.history = []
            self.shape = disp.shape
        self.geometry_signature = geometry_signature
        if not self.options.enabled:
            return disp
        if self.options.method == 'median':
            return self._median(disp)
        return self._ema(disp)

    def _ema(self, disp: HostArray) -> HostArray:
        alpha = self.options.alpha
        if self.prev is None or self.prev.shape != disp.shape:
            self.prev = disp.copy()
            return disp
        result = alpha * disp + (1.0 - alpha) * self.prev
        invalid = ~(np.isfinite(disp) & (disp > 0))
        result[invalid] = self.prev[invalid]
        self.prev = result
        return result

    def _median(self, disp: HostArray) -> HostArray:
        valid = np.isfinite(disp) & (disp > 0)
        frame = np.where(valid, disp, np.nan)
        self.history.append(frame)
        if len(self.history) > self.options.window:
            self.history.pop(0)
        stack = np.stack(self.history)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            result = np.nanmedian(stack, axis=0)
        result = np.where(np.isnan(result), 0.0, result).astype(np.float32)
        self.prev = result
        return result
