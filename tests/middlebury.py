"""Middlebury 2021 stereo dataset helpers for the opt-in regression test.

Downloads the per-scene rectified image pair, calibration and ground-truth
disparity into a local cache, parses the Middlebury ``calib.txt`` and ``.pfm``
formats, and builds a :class:`StereoGeometry` matching the pipeline's
reprojection convention. Nothing here runs during the default suite; the
regression test gates downloads behind an explicit environment flag.
"""

from __future__ import annotations

import os
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from stereoscopia.contracts import StereoGeometry

BASE_URL = 'https://vision.middlebury.edu/stereo/data/scenes2021/data'
DEFAULT_CACHE = Path.home() / '.cache' / 'stereoscopia' / 'middlebury2021'
DEFAULT_SCENES = ('artroom1',)
SCENES = (
    'artroom1', 'artroom2', 'bandsaw1', 'bandsaw2', 'chess1', 'chess2',
    'chess3', 'curule1', 'curule2', 'curule3', 'ladder1', 'ladder2',
    'octogons1', 'octogons2', 'pendulum1', 'pendulum2', 'podium1', 'skates1',
    'skates2', 'skiboots1', 'skiboots2', 'skiboots3', 'traproom1', 'traproom2',
)
_SCENE_FILES = ('calib.txt', 'im0.png', 'im1.png', 'disp0.pfm')


def cache_dir() -> Path:
    override = os.environ.get('STEREOSCOPIA_MIDDLEBURY_CACHE')
    return Path(override).expanduser() if override else DEFAULT_CACHE


def requested_scenes() -> tuple[str, ...]:
    raw = os.environ.get('STEREOSCOPIA_MIDDLEBURY_SCENES')
    if not raw:
        return DEFAULT_SCENES
    names = tuple(item.strip() for item in raw.split(',') if item.strip())
    unknown = [name for name in names if name not in SCENES]
    if unknown:
        raise ValueError(
            f'unknown Middlebury 2021 scenes: {unknown}; choose from {SCENES}')
    return names


def enabled() -> bool:
    return os.environ.get('STEREOSCOPIA_MIDDLEBURY', '').lower() in (
        '1', 'true', 'yes', 'on')


@dataclass(frozen=True)
class MiddleburyCalib:
    cam0: np.ndarray
    cam1: np.ndarray
    doffs: float
    baseline_mm: float
    width: int
    height: int
    ndisp: int
    vmin: float
    vmax: float

    @property
    def focal_px(self) -> float:
        return float(self.cam0[0, 0])

    @property
    def baseline_m(self) -> float:
        return self.baseline_mm / 1000.0


def _parse_matrix(text: str) -> np.ndarray:
    body = text[text.index('[') + 1:text.index(']')]
    rows = [[float(value) for value in row.split()]
            for row in body.split(';')]
    matrix = np.asarray(rows, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f'camera matrix must be 3x3: {text!r}')
    return matrix


def parse_calib(path: Path) -> MiddleburyCalib:
    values: dict[str, str] = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or '=' not in line:
            continue
        key, value = line.split('=', 1)
        values[key.strip()] = value.strip()
    return MiddleburyCalib(
        cam0=_parse_matrix(values['cam0']),
        cam1=_parse_matrix(values['cam1']),
        doffs=float(values.get('doffs', '0')),
        baseline_mm=float(values['baseline']),
        width=int(values['width']),
        height=int(values['height']),
        ndisp=int(values['ndisp']),
        vmin=float(values.get('vmin', '0')),
        vmax=float(values.get('vmax', '0')),
    )


def read_pfm(path: Path) -> np.ndarray:
    with open(path, 'rb') as handle:
        header = handle.readline().rstrip().decode('ascii')
        if header not in ('PF', 'Pf'):
            raise ValueError(f'not a PFM file: {path}')
        color = header == 'PF'
        width, height = (int(value) for value in handle.readline().split())
        scale = float(handle.readline().rstrip())
        endian = '<' if scale < 0 else '>'
        data = np.fromfile(handle, dtype=f'{endian}f4')
    channels = 3 if color else 1
    expected = height * width * channels
    if data.size != expected:
        raise ValueError(f'PFM size mismatch: {data.size} != {expected}')
    shape = (height, width, channels) if color else (height, width)
    # Middlebury stores disparity directly in pixels; the header scale only
    # encodes byte order (its magnitude is a 1/255 normalization quirk).
    image = np.flipud(data.reshape(shape))
    return np.ascontiguousarray(image, dtype=np.float32)


def download_scene(scene: str, cache: Path) -> Path:
    if scene not in SCENES:
        raise ValueError(f'unknown Middlebury 2021 scene: {scene}')
    target = cache / scene
    target.mkdir(parents=True, exist_ok=True)
    for name in _SCENE_FILES:
        destination = target / name
        if destination.is_file() and destination.stat().st_size > 0:
            continue
        url = f'{BASE_URL}/{scene}/{name}'
        partial = destination.with_suffix(destination.suffix + '.download')
        request = urllib.request.Request(
            url, headers={'User-Agent': 'stereoscopia-middlebury-regression'})
        try:
            with urllib.request.urlopen(request, timeout=120) as response, \
                    open(partial, 'wb') as handle:
                shutil.copyfileobj(response, handle)
            if partial.stat().st_size == 0:
                raise RuntimeError(f'empty download: {url}')
            partial.replace(destination)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
    return target


@dataclass(frozen=True)
class MiddleburyScene:
    name: str
    left: np.ndarray
    right: np.ndarray
    disparity: np.ndarray
    calib: MiddleburyCalib


def load_scene(scene: str, cache: Path | None = None) -> MiddleburyScene:
    folder = download_scene(scene, cache or cache_dir())
    calib = parse_calib(folder / 'calib.txt')
    left = cv2.imread(str(folder / 'im0.png'), cv2.IMREAD_GRAYSCALE)
    right = cv2.imread(str(folder / 'im1.png'), cv2.IMREAD_GRAYSCALE)
    disparity = read_pfm(folder / 'disp0.pfm')
    if left is None or right is None:
        raise FileNotFoundError(f'could not decode Middlebury images: {scene}')
    if left.shape != (calib.height, calib.width):
        raise ValueError(
            f'{scene} image shape {left.shape} != calib '
            f'{(calib.height, calib.width)}')
    if disparity.shape != left.shape:
        raise ValueError(
            f'{scene} disparity shape {disparity.shape} != {left.shape}')
    return MiddleburyScene(scene, left, right, disparity, calib)


def geometry_for(calib: MiddleburyCalib) -> StereoGeometry:
    """Identity rectification maps plus a Middlebury-calibrated Q.

    The views are already rectified, so the remap maps are identity. ``Q``
    reproduces ``Z = f * B / (d + doffs)`` (metres) under the pipeline's
    ``points = Q @ (x, y, d, 1)`` reprojection convention.
    """
    rows, columns = np.mgrid[0:calib.height, 0:calib.width]
    map_x = columns.astype(np.float32)
    map_y = rows.astype(np.float32)
    focal = calib.focal_px
    cx0 = float(calib.cam0[0, 2])
    cy = float(calib.cam0[1, 2])
    baseline = calib.baseline_m
    q_matrix = np.array([
        [baseline, 0.0, 0.0, -cx0 * baseline],
        [0.0, baseline, 0.0, -cy * baseline],
        [0.0, 0.0, 0.0, focal * baseline],
        [0.0, 0.0, 1.0, calib.doffs],
    ], dtype=np.float64)
    return StereoGeometry(
        map_x.copy(), map_y.copy(), map_x.copy(), map_y.copy(),
        q_matrix, focal, baseline)


def adapt_num_disparities(backend: str, ndisp: int) -> int:
    """Round the scene disparity bound to a backend-legal search range."""
    if ndisp <= 0:
        raise ValueError('ndisp must be positive')
    if backend == 'opencv_cpu':
        return ((ndisp + 15) // 16) * 16
    if backend == 'opencv_gpu':
        for allowed in (64, 128, 256):
            if allowed >= ndisp:
                return allowed
        return 256
    return ndisp
