"""CPU reference backend using OpenCV primitives."""

from __future__ import annotations

from typing import Any, ClassVar

import cv2
import numpy as np

from ..contracts import (BackendCapabilities, Buffer, BufferLayout,
                         BufferRole, CapturedFrame, DenoiseOptions,
                         DisparityFrame, DisparityOptions, FrameGeometry,
                         HostArray, LayoutKind, MedianBlurOptions,
                         MetricDepthFrame, MorphCloseOptions, OptionCapability,
                         PipelinePlan, PointCloudFrame, RoiOptions, StageKind,
                         StereoGeometry, StereoPair, TemporalOptions)
from .base import BackendUnavailable
from .capture import split_capture
from .cpu_ops import CpuDenoiser, TemporalFilter, median_blur, morph_close

_CAPTURE_LAYOUTS = frozenset({'yuyv', 'mono', 'bgr'})
_STAGES = frozenset(StageKind)
_SGBM_DISPARITY_ALIGNMENT = 16


class OpenCvCpuBackend:
    """Stereo pipeline running entirely on the CPU through OpenCV."""

    name: ClassVar[str] = 'opencv_cpu'
    capabilities: ClassVar[BackendCapabilities] = BackendCapabilities(
        compute=True, presentation=False, stages=_STAGES,
        capture_layouts=_CAPTURE_LAYOUTS,
        host_stages=_STAGES, host_export_cost='copy',
        option_ranges=(
            OptionCapability(
                StageKind.DISPARITY, 'num_disparities',
                multiple_of=_SGBM_DISPARITY_ALIGNMENT),
        ))

    @classmethod
    def is_available(cls) -> bool:
        return True

    @classmethod
    def unavailable_reason(cls) -> str:
        return ''

    @classmethod
    def preflight_options(cls, plan: PipelinePlan, options: Any) -> None:
        cls.capabilities.require_option(
            StageKind.DISPARITY, 'num_disparities',
            plan.disparity_options.num_disparities)

    @classmethod
    def preflight_capture(cls, plan: PipelinePlan, width: int,
                          height: int) -> None:
        disparity = plan.disparity_options
        required = (disparity.min_disparity + disparity.num_disparities +
                    disparity.block_size // 2)
        if width <= required:
            raise ValueError(
                'opencv_cpu requires the disparity-stage image width to be '
                'greater than min_disparity + num_disparities + block_size/2 '
                f'= {required} (got {width})')

    def __init__(self, plan: PipelinePlan, geometry: StereoGeometry,
                 options: Any = None):
        self.preflight_options(plan, options)
        self.plan = plan
        self.geometry = geometry
        self.disparity_options = plan.disparity_options
        self._matchers: dict[DisparityOptions, cv2.StereoSGBM] = {}
        self._temporal: dict[str, TemporalFilter] = {}

    def import_capture(self, frame: CapturedFrame) -> StereoPair:
        left, right = split_capture(frame)
        if frame.lease is not None:
            frame.lease.release()
        eye_height, eye_width = left.shape[:2]
        return StereoPair(
            Buffer.host(left, BufferRole.RAW_EYE),
            Buffer.host(right, BufferRole.RAW_EYE),
            FrameGeometry.identity(eye_width, eye_height),
            frame.spec, frame.sequence, frame.timestamp)

    def import_pair(self, pair: StereoPair) -> StereoPair:
        if not isinstance(pair.left.data, np.ndarray) or not isinstance(
                pair.right.data, np.ndarray):
            raise TypeError('opencv_cpu requires host stereo pairs')
        return pair

    def capture_host_buffer(self, spec: Any) -> HostArray | None:
        return None

    def rectify(self, pair: StereoPair) -> StereoPair:
        left = pair.left.data
        right = pair.right.data
        left_rect = cv2.remap(
            left, self.geometry.left_map_x, self.geometry.left_map_y,
            cv2.INTER_LINEAR)
        right_rect = cv2.remap(
            right, self.geometry.right_map_x, self.geometry.right_map_y,
            cv2.INTER_LINEAR)
        height, width = left_rect.shape[:2]
        return StereoPair(
            Buffer.host(left_rect, BufferRole.RECTIFIED_EYE),
            Buffer.host(right_rect, BufferRole.RECTIFIED_EYE),
            FrameGeometry.identity(width, height),
            pair.spec, pair.sequence, pair.timestamp)

    def resize_pair(self, pair: StereoPair, width: int,
                    height: int) -> StereoPair:
        interpolation = (cv2.INTER_AREA if width < pair.geometry.width
                         else cv2.INTER_LINEAR)
        return StereoPair(
            self.resize_buffer(pair.left, width, height, interpolation),
            self.resize_buffer(pair.right, width, height, interpolation),
            pair.geometry.rescaled(width, height),
            pair.spec, pair.sequence, pair.timestamp)

    def resize_disparity(self, disparity: DisparityFrame, width: int,
                         height: int) -> DisparityFrame:
        scale = width / disparity.geometry.width
        data = cv2.resize(
            disparity.data.data, (width, height),
            interpolation=cv2.INTER_LINEAR).astype(np.float32) * scale
        buffer = Buffer.host(data, BufferRole.DISPARITY)
        return DisparityFrame(
            buffer,
            disparity.geometry.rescaled(width, height, scale),
            self.validity_mask(buffer))

    def resize_buffer(self, buffer: Buffer, width: int, height: int,
                      interpolation: int | None = None) -> Buffer:
        if (width, height) == (buffer.extent[0], buffer.extent[1]):
            return buffer
        if interpolation is None:
            interpolation = (cv2.INTER_AREA if width < buffer.extent[0]
                             else cv2.INTER_LINEAR)
        data = cv2.resize(buffer.data, (width, height),
                          interpolation=interpolation)
        return Buffer.host(data, buffer.layout.role, buffer.layout.channel_order)

    def crop(self, buffer: Buffer, top: int, left: int,
             right: int, bottom: int) -> Buffer:
        height, width = buffer.extent[1], buffer.extent[0]
        data = buffer.data[top:height - bottom, left:width - right]
        return Buffer.host(
            np.ascontiguousarray(data), buffer.layout.role,
            buffer.layout.channel_order)

    def denoise(self, buffer: Buffer, options: DenoiseOptions) -> Buffer:
        if not options.enabled:
            return buffer
        data = CpuDenoiser(options).apply(buffer.data)
        return Buffer.host(data, buffer.layout.role, buffer.layout.channel_order)

    def median_blur(self, buffer: Buffer,
                    options: MedianBlurOptions) -> Buffer:
        if not options.enabled:
            return buffer
        data = median_blur(buffer.data, options)
        return Buffer.host(data, buffer.layout.role, buffer.layout.channel_order)

    def validity_mask(self, buffer: Buffer) -> Buffer:
        data = buffer.data
        valid = np.isfinite(data) & (data > 0)
        return Buffer.host(valid, BufferRole.VALIDITY)

    def morph_close(self, disparity: DisparityFrame,
                    options: MorphCloseOptions) -> DisparityFrame:
        if not options.enabled:
            return disparity
        data = morph_close(disparity.data.data, options)
        buffer = Buffer.host(data, BufferRole.DISPARITY)
        return DisparityFrame(
            buffer, disparity.geometry, self.validity_mask(buffer))

    def temporal(self, stage_id: str, disparity: DisparityFrame,
                 options: TemporalOptions) -> DisparityFrame:
        if not options.enabled:
            return disparity
        filter_ = self._temporal.get(stage_id)
        if filter_ is None or filter_.options != options:
            filter_ = TemporalFilter(options, disparity.data.shape)
            self._temporal[stage_id] = filter_
        data = filter_.apply(
            disparity.data.data.astype(np.float32, copy=False),
            disparity.geometry.signature)
        buffer = Buffer.host(data, BufferRole.DISPARITY)
        return DisparityFrame(
            buffer, disparity.geometry, self.validity_mask(buffer))

    def filter_points(self, points: PointCloudFrame,
                      options: RoiOptions) -> PointCloudFrame:
        if not options.enabled:
            return points
        data = points.data.data
        valid = np.isfinite(data).all(axis=2)
        minimum = np.asarray(options.min, dtype=np.float32)
        maximum = np.asarray(options.max, dtype=np.float32)
        valid &= ((data >= minimum) & (data <= maximum)).all(axis=2)
        if points.validity is not None:
            valid &= points.validity.data.astype(bool)
        return PointCloudFrame(
            points.data, points.geometry,
            Buffer.host(valid, BufferRole.VALIDITY))

    def match(self, pair: StereoPair,
              options: DisparityOptions) -> DisparityFrame:
        matcher = self._matchers.get(options)
        if matcher is None:
            matcher = cv2.StereoSGBM.create(
                minDisparity=options.min_disparity,
                numDisparities=options.num_disparities,
                blockSize=options.block_size,
                P1=8 * options.block_size ** 2,
                P2=32 * options.block_size ** 2,
                disp12MaxDiff=options.disp12_max_diff,
                uniquenessRatio=options.uniqueness_ratio,
                speckleWindowSize=options.speckle_window_size,
                speckleRange=options.speckle_range,
                mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
            self._matchers[options] = matcher
        left = pair.left.data
        right = pair.right.data
        gray_left = (left if left.ndim == 2 else
                     cv2.cvtColor(left, cv2.COLOR_BGR2GRAY))
        gray_right = (right if right.ndim == 2 else
                      cv2.cvtColor(right, cv2.COLOR_BGR2GRAY))
        raw = matcher.compute(gray_left, gray_right).astype(np.float32) / 16.0
        valid = np.isfinite(raw) & (raw > 0)
        return DisparityFrame(
            Buffer.host(raw, BufferRole.DISPARITY), pair.geometry,
            Buffer.host(valid, BufferRole.VALIDITY))

    def metric_depth(self, disparity: DisparityFrame,
                     geometry: StereoGeometry) -> MetricDepthFrame:
        q_matrix = disparity.effective_q(geometry.Q)
        data = disparity.data.data.astype(np.float64)
        height, width = data.shape
        rows, columns = np.mgrid[0:height, 0:width]
        with np.errstate(divide='ignore', invalid='ignore'):
            numerator = (q_matrix[2, 0] * columns + q_matrix[2, 1] * rows +
                         q_matrix[2, 2] * data + q_matrix[2, 3])
            denominator = (q_matrix[3, 0] * columns +
                           q_matrix[3, 1] * rows +
                           q_matrix[3, 2] * data + q_matrix[3, 3])
            depth = numerator / denominator
        valid = (np.isfinite(data) & (data > 0) & np.isfinite(depth) &
                 (depth > 0))
        if disparity.validity is not None:
            valid &= disparity.validity.data.astype(bool)
        depth = np.where(valid, depth, 0.0).astype(np.float32)
        return MetricDepthFrame(
            Buffer.host(depth, BufferRole.DEPTH), disparity.geometry,
            Buffer.host(valid, BufferRole.VALIDITY))

    def reproject(self, disparity: DisparityFrame,
                  geometry: StereoGeometry) -> PointCloudFrame:
        q_matrix = disparity.effective_q(geometry.Q).astype(np.float32)
        points = cv2.reprojectImageTo3D(
            disparity.data.data.astype(np.float32), q_matrix)
        valid = (np.isfinite(disparity.data.data) &
                 (disparity.data.data > 0) &
                 np.isfinite(points).all(axis=2))
        if disparity.validity is not None:
            valid &= disparity.validity.data.astype(bool)
        return PointCloudFrame(
            Buffer.host(points, BufferRole.POINTS, 'xyz'),
            disparity.geometry,
            Buffer.host(valid, BufferRole.VALIDITY))

    def export_host(self, buffer: Buffer,
                    color_order: str | None = None) -> HostArray:
        array = np.ascontiguousarray(buffer.data)
        if (color_order is not None and array.ndim == 3 and
                array.shape[2] >= 3):
            current = buffer.layout.channel_order
            if current != color_order:
                if {current, color_order} == {'bgr', 'rgb'}:
                    array = np.ascontiguousarray(array[..., ::-1])
        return array.copy()

    def reset(self) -> None:
        self._temporal.clear()

    def synchronize(self) -> None:
        return None

    def close(self) -> None:
        self._temporal.clear()
