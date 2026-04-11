"""Shared capture decoding helpers used by compute backends."""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from ..contracts import (Buffer, BufferRole, CapturedFrame, CaptureLease,
                         CaptureSpec, HostArray)

_YUYV = {'YUYV', 'YUY2'}
_PLANAR_YUV = {'NV12', 'NV21', 'I420', 'YV12', 'YU12'}


def _planar_luma(raw: HostArray, width: int,
                 height: int) -> HostArray:
    if raw.size != height * width * 3 // 2:
        raise ValueError(f'unsupported planar YUV layout: {raw.shape}')
    return raw.reshape(height * 3 // 2, width)[:height]


def split_capture(frame: CapturedFrame) -> tuple[HostArray, HostArray]:
    """Decode a captured stereo frame into left/right host eye images."""
    raw = frame.buffer.data
    if not isinstance(raw, np.ndarray):
        raise TypeError('capture decoding requires host memory')
    spec = frame.spec
    left, right = _split(spec, raw)
    left = np.ascontiguousarray(left)
    right = np.ascontiguousarray(right)
    if left.shape[:2] != (spec.eye_height, spec.eye_width):
        raise ValueError(
            'capture layout does not match the negotiated capture spec: '
            f'got {left.shape[:2]}, expected '
            f'{(spec.eye_height, spec.eye_width)}')
    if right.shape != left.shape:
        raise ValueError('decoded left/right eye shapes must match')
    return left, right


def _split(spec: CaptureSpec, raw: HostArray) -> tuple[HostArray, HostArray]:
    fourcc = spec.fourcc.upper()
    width, height = spec.width, spec.height
    eye_width = spec.eye_width

    if fourcc in _YUYV:
        image = _yuyv_luma(raw, width, height)
        if image.shape[1] < eye_width * 2:
            raise ValueError('YUYV frame is narrower than two eye images')
        return image[:, :eye_width], image[:, eye_width:eye_width * 2]

    if fourcc in _PLANAR_YUV and raw.size == height * width * 3 // 2:
        image = _planar_luma(raw, width, height)
        return image[:, :eye_width], image[:, eye_width:eye_width * 2]

    if raw.ndim == 3 and raw.shape[1] == width:
        eye = raw
        return eye[:, :eye_width], eye[:, eye_width:eye_width * 2]
    if raw.ndim == 2 and raw.shape[1] == width:
        return raw[:, :eye_width], raw[:, eye_width:eye_width * 2]
    raise ValueError(f'unsupported capture layout: {raw.shape}')


def _yuyv_luma(raw: HostArray, width: int, height: int) -> HostArray:
    if raw.ndim == 3 and raw.shape[2] == 2:
        return raw[:, :, 0]
    if raw.ndim == 2 and raw.shape[1] == width * 2:
        return raw.reshape(raw.shape[0], width, 2)[:, :, 0]
    if raw.size == height * width * 2:
        return raw.reshape(height, width, 2)[:, :, 0]
    if raw.size == height * width * 3 // 2:
        return raw.reshape(height * 3 // 2, width)[:height]
    if raw.ndim == 2 and raw.shape[1] == width:
        return raw
    if raw.ndim == 3 and raw.shape[2] == 3:
        return cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    raise ValueError(f'unsupported YUYV capture layout: {raw.shape}')


def capture_adapter(spec: CaptureSpec, raw: HostArray) -> str:
    """Return the validated raw-layout adapter used for a capture frame."""
    array = np.asarray(raw)
    shape = array.shape
    fourcc = spec.fourcc.upper()
    if fourcc in _YUYV:
        if array.ndim == 3 and shape[2] == 2:
            return 'yuyv-2lane'
        if array.ndim == 2 and shape[1] == spec.width * 2:
            return 'yuyv-packed'
        if array.size == spec.height * spec.width * 3 // 2:
            return 'yuyv-planar'
        if array.ndim == 2 and shape[1] == spec.width:
            return 'gray'
        return 'bgr'
    if (fourcc in _PLANAR_YUV and
            array.size == spec.height * spec.width * 3 // 2):
        return f'{fourcc.lower()}-planar'
    if array.ndim == 3 and shape[2] >= 3:
        return 'bgr'
    return 'gray'


def capture_buffer(raw: HostArray, spec: CaptureSpec,
                   sequence: int = 0, timestamp: float = 0.0,
                   lease: CaptureLease | None = None) -> CapturedFrame:
    array = np.asarray(raw)
    validate_capture_layout(array, spec)
    shape = tuple(int(value) for value in array.shape)
    if spec.raw_shape is not None and shape != spec.raw_shape:
        raise ValueError(
            'capture frame layout changed mid-stream: '
            f'got {shape}, first validated layout was {spec.raw_shape}')
    adapter = capture_adapter(spec, array)
    if spec.adapter is not None and adapter != spec.adapter:
        raise ValueError(
            'capture adapter changed mid-stream: '
            f'got {adapter}, first validated adapter was {spec.adapter}')
    if spec.raw_shape is None or spec.adapter is None:
        spec = replace(spec, raw_shape=shape, adapter=adapter)
    fourcc = spec.fourcc.upper()
    if fourcc in _YUYV:
        channel_order = 'yuyv'
    elif (fourcc in _PLANAR_YUV and
          array.size == spec.height * spec.width * 3 // 2):
        channel_order = 'yuv420'
    elif array.ndim == 3 and array.shape[2] >= 3:
        channel_order = 'bgr'
    else:
        channel_order = 'gray'
    buffer = Buffer.host(array, BufferRole.RAW_EYE, channel_order)
    return CapturedFrame(spec, buffer, sequence, timestamp, lease)


def validate_capture_layout(raw: HostArray, spec: CaptureSpec) -> None:
    """Reject frames that do not match the negotiated capture layout."""
    array = np.asarray(raw)
    shape = array.shape
    height, width = spec.height, spec.width
    fourcc = spec.fourcc.upper()
    if fourcc in _YUYV:
        expected = (
            (array.ndim == 3 and shape[2] == 2 and
             shape[:2] == (height, width)) or
            (array.ndim == 2 and shape == (height, width * 2)) or
            (array.ndim == 2 and shape == (height, width)) or
            (array.ndim == 3 and shape[2] == 3 and
             shape[:2] == (height, width)) or
            array.size == height * width * 3 // 2)
    elif fourcc in _PLANAR_YUV:
        expected = (
            (array.ndim == 2 and shape == (height, width)) or
            (array.ndim == 3 and shape[:2] == (height, width) and
             shape[2] in (1, 3)) or
            array.size == height * width * 3 // 2)
    elif spec.channels == 3:
        expected = (array.ndim == 3 and shape[:2] == (height, width) and
                    shape[2] == 3)
    else:
        expected = (
            (array.ndim == 2 and shape == (height, width)) or
            (array.ndim == 3 and shape[:2] == (height, width) and
             shape[2] in (1, 3)))
    if not expected:
        raise ValueError(
            'capture frame layout does not match the negotiated capture '
            f'spec: got {shape}, expected {spec.width}x{spec.height} '
            f'{spec.fourcc} ({spec.channels} channels)')
