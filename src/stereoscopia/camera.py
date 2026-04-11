import re
import shutil
import subprocess
import time
from typing import Any, Callable

import cv2
import numpy as np

from .backends.capture import capture_buffer
from .contracts import (CaptureLease, CaptureOptions, CapturedFrame,
                        CaptureSpec, HostArray)

_YUYV_FOURCCS = {'YUYV', 'YUY2'}
_PLANAR_YUV_FOURCCS = {'NV12', 'NV21', 'I420', 'YV12', 'YU12'}
_PLANAR_YUV_TO_BGR = {
    'NV12': cv2.COLOR_YUV2BGR_NV12,
    'NV21': cv2.COLOR_YUV2BGR_NV21,
    'I420': cv2.COLOR_YUV2BGR_I420,
    'YV12': cv2.COLOR_YUV2BGR_YV12,
    'YU12': cv2.COLOR_YUV2BGR_I420,
}


def query_camera_modes(index: int) -> dict[str, dict[tuple[int, int], list[float]]]:
    if shutil.which('v4l2-ctl') is None:
        return {}
    device = f'/dev/video{index}'
    try:
        proc = subprocess.run(['v4l2-ctl', '--list-formats-ext', '-d', device],
                              capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f'Could not query {device}: {exc}')
        return {}
    if proc.returncode != 0:
        message = proc.stderr.strip() or f'exit status {proc.returncode}'
        print(f'Could not query {device}: {message}')
        return {}

    modes: dict[str, dict[tuple[int, int], list[float]]] = {}
    fourcc = None
    size = None
    for line in proc.stdout.splitlines():
        match = re.search(r"\[\d+\]:\s+'([^']+)'", line)
        if match:
            fourcc = match.group(1)
            modes.setdefault(fourcc, {})
            size = None
            continue
        match = re.search(r'Size:\s+Discrete\s+(\d+)x(\d+)', line)
        if match and fourcc:
            size = (int(match.group(1)), int(match.group(2)))
            modes[fourcc].setdefault(size, [])
            continue
        match = re.search(
            r'Interval:\s+Discrete\s+[\d.]+s\s+\(([\d.]+)\s+fps\)', line)
        if match and fourcc and size:
            modes[fourcc][size].append(float(match.group(1)))
    return modes


def print_camera_modes(modes: dict[str, dict[tuple[int, int], list[float]]]) -> None:
    if not modes:
        return
    print('Supported camera modes:')
    for fourcc, sizes in modes.items():
        print(f'  {fourcc}:')
        for (width, height), rates in sizes.items():
            fps = ', '.join(f'{rate:g}' for rate in rates)
            print(f'    {width}x{height}: {fps} fps')


def check_mode(modes: dict[str, dict[tuple[int, int], list[float]]],
               fourcc: str, width: int, height: int, fps: float) -> None:
    if not modes:
        return
    rates = modes.get(fourcc, {}).get((width, height))
    if rates is None:
        print(f'Warning: {fourcc} {width}x{height} not reported as supported')
    elif not any(abs(rate - fps) < 0.5 for rate in rates):
        available = ', '.join(f'{rate:g}' for rate in rates)
        print(f'Warning: {fps:g} fps not supported at {width}x{height} '
              f'{fourcc} (available: {available})')


def _open_capture(index: int) -> cv2.VideoCapture:
    # DSHOW way slower on Win10
    #if sys.platform == 'win32' and hasattr(cv2, 'CAP_DSHOW'):
    #    cam = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    #    if cam.isOpened():
    #        return cam
    #    cam.release()
    return cv2.VideoCapture(index)


def camera_frame_for_video(frame: Any, cfg: dict[str, Any]) -> Any:
    fourcc = str(cfg['fourcc']).upper()
    width = int(cfg['width'])
    height = int(cfg['height'])
    if fourcc in _YUYV_FOURCCS:
        if frame.ndim == 3 and frame.shape[2] == 2:
            return cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_YUY2)
        if frame.ndim == 2 and frame.shape[1] == width * 2:
            packed = frame.reshape(frame.shape[0], width, 2)
            return cv2.cvtColor(packed, cv2.COLOR_YUV2BGR_YUY2)
        if frame.size == height * width * 2:
            packed = frame.reshape(height, width, 2)
            return cv2.cvtColor(packed, cv2.COLOR_YUV2BGR_YUY2)
        if frame.size == height * width * 3 // 2:
            planar = frame.reshape(height * 3 // 2, width)
            return cv2.cvtColor(planar, cv2.COLOR_YUV2BGR_I420)
        if frame.ndim == 2 and frame.shape[1] == width:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.ndim == 3 and frame.shape[2] == 3:
            return frame
        raise ValueError(
            f'Unsupported YUYV camera frame layout: {frame.shape}')
    if fourcc in _PLANAR_YUV_FOURCCS:
        if frame.size == height * width * 3 // 2:
            planar = frame.reshape(height * 3 // 2, width)
            return cv2.cvtColor(planar, _PLANAR_YUV_TO_BGR[fourcc])
        if frame.ndim == 3 and frame.shape[2] == 3:
            return frame
        if frame.ndim == 2 and frame.shape == (height, width):
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if (frame.ndim == 3 and frame.shape[:2] == (height, width) and
                frame.shape[2] == 1):
            return cv2.cvtColor(frame[:, :, 0], cv2.COLOR_GRAY2BGR)
        raise ValueError(
            f'Unsupported planar YUV camera frame layout: {frame.shape}')
    return frame


def _decode_fourcc(value: float) -> str | None:
    code = int(value)
    if code <= 0:
        return None
    decoded = ''.join(
        chr((code >> (8 * index)) & 0xFF) for index in range(4))
    if (not decoded.strip() or
            any(not 32 <= ord(char) <= 126 for char in decoded)):
        return None
    return decoded.upper()


def negotiated_fourcc(capture: Any, requested: str) -> str:
    """Return the format an opened ``VideoCapture`` actually negotiated."""
    getter = getattr(capture, 'get', None)
    if getter is None:
        return requested.upper()
    try:
        decoded = _decode_fourcc(float(getter(cv2.CAP_PROP_FOURCC)))
    except (AttributeError, TypeError, ValueError, cv2.error):
        return requested.upper()
    return requested.upper() if decoded is None else decoded


def open_camera(cfg: dict[str, Any]) -> tuple[cv2.VideoCapture, int, int, float]:
    index = int(cfg['index'])
    modes = query_camera_modes(index)
    print_camera_modes(modes)

    cam = _open_capture(index)
    if not cam.isOpened():
        cam.release()
        raise RuntimeError(
            f'Could not open camera {index}; check the device index and '
            'permissions')
    fourcc = str(cfg['fourcc']).upper()
    cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*fourcc))
    if fourcc in _YUYV_FOURCCS:
        cam.set(cv2.CAP_PROP_CONVERT_RGB, 0)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, int(cfg['width']))
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cfg['height']))
    cam.set(cv2.CAP_PROP_FPS, float(cfg['fps']))

    frame_width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_fps = cam.get(cv2.CAP_PROP_FPS)
    frame_fourcc = negotiated_fourcc(cam, fourcc)

    print(f"Camera {index}: requested {cfg['width']}x{cfg['height']} @ "
          f"{cfg['fps']:g} fps {fourcc}, got {frame_width}x{frame_height} @ "
          f"{frame_fps:g} fps {frame_fourcc}")
    if frame_fourcc != fourcc:
        print(f'Warning: camera negotiated {frame_fourcc} instead of '
              f'requested {fourcc}')
    check_mode(modes, fourcc, int(cfg['width']), int(cfg['height']),
               float(cfg['fps']))

    return cam, frame_width, frame_height, frame_fps


def capture_spec(options: CaptureOptions, frame_width: int,
                 frame_height: int, negotiated_format: str | None = None,
                 negotiated_fps: float | None = None) -> CaptureSpec:
    if frame_width <= 0 or frame_height <= 0 or frame_width % 2:
        raise ValueError(
            'capture dimensions must be positive and width must be even')
    requested = options.fourcc.upper()
    fourcc = (negotiated_format or requested).upper()
    if not fourcc:
        raise ValueError('capture format must not be empty')
    fps = float(options.fps)
    if negotiated_fps is not None and negotiated_fps > 0:
        fps = float(negotiated_fps)
    if fourcc in _YUYV_FOURCCS:
        channels = 2
    elif fourcc.startswith(('BGR', 'RGB')):
        channels = 3
    else:
        channels = 1
    return CaptureSpec(
        width=frame_width,
        height=frame_height,
        fps=fps,
        fourcc=fourcc,
        layout='side-by-side',
        eye_width=frame_width // 2,
        eye_height=frame_height,
        channels=channels,
        requested_fourcc=requested)


def open_video_writer(path: str, fourcc: str, fps: float,
                      size: tuple[int, int]) -> cv2.VideoWriter:
    writer = cv2.VideoWriter(
        path, cv2.VideoWriter.fourcc(*fourcc), fps, size)
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f'Could not open video writer for {path}')
    return writer


def raw_capture_shape(spec: CaptureSpec) -> tuple[int, ...]:
    if spec.raw_shape is not None:
        return spec.raw_shape
    if spec.fourcc.upper() in _PLANAR_YUV_FOURCCS:
        return (spec.height * 3 // 2, spec.width)
    if spec.channels == 1:
        return (spec.height, spec.width)
    return (spec.height, spec.width, spec.channels)


class OpenCvCameraSource:
    def __init__(self, capture: cv2.VideoCapture, spec: CaptureSpec,
                 allocator: Callable[[CaptureSpec], HostArray | None]
                 | None = None,
                 clock: Callable[[], float] = time.perf_counter):
        self.capture = capture
        self.spec = spec
        self.sequence = 0
        self._allocator = allocator
        self._clock = clock
        self._free: list[HostArray] = []
        if allocator is not None:
            first = allocator(spec)
            if first is not None:
                self._free.append(first)

    def read(self) -> CapturedFrame | None:
        ok, raw = self.capture.read()
        if not ok:
            return None
        data = raw
        lease = None
        if self._allocator is not None:
            buffer = (self._free.pop() if self._free
                      else self._allocator(self.spec))
            if buffer is not None:
                try:
                    target = (buffer if buffer.shape == raw.shape
                              else buffer.reshape(raw.shape))
                    np.copyto(target, raw)
                except (ValueError, TypeError):
                    buffer = None
                if buffer is not None:
                    data = buffer

                    def release_buffer(owned: HostArray = buffer) -> None:
                        self._free.append(owned)

                    lease = CaptureLease(release_buffer)
        self.sequence += 1
        frame = capture_buffer(
            data, self.spec, self.sequence, self._clock(), lease)
        self.spec = frame.spec
        return frame

    def release(self) -> None:
        self._free.clear()
        self.capture.release()
