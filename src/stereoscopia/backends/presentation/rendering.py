"""Shared rendering helpers for presentation adapters."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from ...contracts import Array


def _bgr_source(color: Array, shape: tuple[int, int]) -> Array:
    image = np.asarray(color)
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    elif image.ndim == 3:
        if image.shape[2] == 1:
            image = np.repeat(image, 3, axis=2)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        elif image.shape[2] >= 3:
            image = image[:, :, :3]
        else:
            raise ValueError(
                f'Unsupported color source: {image.shape}')
    else:
        raise ValueError(f'Unsupported color source: {image.shape}')
    if image.shape[:2] != shape:
        shrinking = (shape[0] < image.shape[0] or
                     shape[1] < image.shape[1])
        image = cv2.resize(
            image, (shape[1], shape[0]),
            interpolation=cv2.INTER_AREA if shrinking
            else cv2.INTER_LINEAR)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def _apply_colormap(image: Array, mode: str) -> Array:
    if mode == 'grayscale':
        return image
    if mode == 'heatmap':
        return cv2.applyColorMap(image, cv2.COLORMAP_JET)
    raise ValueError(f'Unsupported image display mode: {mode}')


def visualize_image(image: Array, mode: str) -> Array:
    if mode == 'rgb':
        return image
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    if mode == 'grayscale':
        return gray
    if mode == 'heatmap':
        return _apply_colormap(gray, mode)
    raise ValueError(f'Unsupported camera display mode: {mode}')


def visualize_disparity(disp: Array, mode: str,
                        color: Array | None = None) -> Array:
    valid = np.isfinite(disp) & (disp > 0)
    if mode == 'color':
        if color is None:
            raise ValueError(
                'disparity.display=color requires an input color image')
        alpha = np.zeros(disp.shape, dtype=np.float32)
        if np.any(valid):
            minimum = float(disp[valid].min())
            maximum = float(disp[valid].max())
            if maximum > minimum:
                alpha[valid] = np.clip(
                    (disp[valid] - minimum) / (maximum - minimum),
                    0.0, 1.0)
        source = _bgr_source(color, disp.shape)
        result = (
            source.astype(np.float32) * alpha[:, :, None]
        ).round().astype(np.uint8)
        result[~valid] = 0
        return result
    gray = np.zeros(disp.shape, dtype=np.uint8)
    if np.any(valid):
        minimum = float(disp[valid].min())
        maximum = float(disp[valid].max())
        if maximum > minimum:
            gray[valid] = np.clip(
                (disp[valid] - minimum) * (255.0 / (maximum - minimum)),
                0, 255).astype(np.uint8)
    result = _apply_colormap(gray, mode)
    if result.ndim == 3:
        result[~valid] = 0
    return result


class PointCloudViewer:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.center: Array | None = None
        self._state: Any = None

    def reset(self) -> None:
        self.center = None
        self._state = None

    def render(self, image: Array, disp: Array,
               points: Array, state: Any) -> Array:
        if state is not self._state:
            self._state = state
            self.center = None
        h, w = disp.shape
        background = tuple(int(v) for v in self.cfg['background'])
        canvas = np.full((h, w, 3), background, dtype=np.uint8)

        valid = np.isfinite(points).all(axis=2) & (disp > 0)
        valid &= points[:, :, 2] > 0
        if self.cfg['max_depth'] > 0:
            valid &= points[:, :, 2] < self.cfg['max_depth']

        ys, xs = np.nonzero(valid)
        step = max(1, int(self.cfg['stride']))
        ys, xs = ys[::step], xs[::step]

        if xs.size:
            cloud = points[ys, xs].astype(np.float32)
            colors = image[ys, xs]
            if colors.ndim == 1:
                colors = np.repeat(colors[:, None], 3, axis=1)
            centroid = cloud.mean(axis=0)
            center = self.center
            if center is None:
                center = centroid
            else:
                center = 0.9 * center + 0.1 * centroid
            self.center = center
            cloud -= center

            cy, sy = np.cos(state.yaw), np.sin(state.yaw)
            cp, sp = np.cos(state.pitch), np.sin(state.pitch)
            rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
            rot_x = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32)
            cloud = cloud @ (rot_x @ rot_y).T
            cloud[:, 2] += state.distance

            front = cloud[:, 2] > 0.05
            cloud, colors = cloud[front], colors[front]
            if cloud.size:
                focal = 0.5 * w / np.tan(np.deg2rad(self.cfg['fov_deg']) / 2)
                u = w / 2 + focal * cloud[:, 0] / cloud[:, 2]
                v = h / 2 + focal * cloud[:, 1] / cloud[:, 2]
                order = np.argsort(cloud[:, 2])[::-1]
                ui = np.rint(u[order]).astype(np.int32)
                vi = np.rint(v[order]).astype(np.int32)
                colors = colors[order]
                radius = max(0, int(self.cfg['point_size']) // 2)
                for oy in range(-radius, radius + 1):
                    for ox in range(-radius, radius + 1):
                        xx = ui + ox
                        yy = vi + oy
                        inside = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
                        canvas[yy[inside], xx[inside]] = colors[inside]

        if self.cfg['show_help']:
            cv2.putText(canvas, 'drag rotate | wheel zoom | r reset | q quit',
                        (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return canvas
