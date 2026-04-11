"""OpenCV CUDA compute backend."""

from __future__ import annotations

from typing import Any, ClassVar

import cv2
import numpy as np

from ..contracts import (BackendCapabilities, Buffer, BufferRole,
                         DisparityFrame, DisparityOptions, FrameGeometry,
                         HostArray, OptionCapability, PipelinePlan,
                         PointCloudFrame, StageKind, StereoGeometry,
                         StereoPair)
from .base import BackendUnavailable
from .opencv_cpu import OpenCvCpuBackend

_REQUIRED_CUDA_FUNCTIONS = ('createStereoSGM', 'remap', 'cvtColor')
_SGM_NUM_DISPARITIES = (64, 128, 256)
_STAGES = frozenset(StageKind)


def _cuda_function(name: str) -> Any:
    function = getattr(cv2.cuda, name, None)
    if function is None:
        raise BackendUnavailable(f'cv2.cuda.{name} is not available')
    return function


class OpenCvGpuBackend(OpenCvCpuBackend):
    """Stereo matching through cv2.cuda; ordered effects stay on the host."""

    name: ClassVar[str] = 'opencv_gpu'
    capabilities: ClassVar[BackendCapabilities] = BackendCapabilities(
        compute=True, presentation=False, stages=_STAGES,
        capture_layouts=frozenset({'yuyv', 'mono', 'bgr'}),
        notes=('image effects run partly on the host',),
        host_stages=_STAGES - {StageKind.DISPARITY},
        option_ranges=(
            OptionCapability(
                StageKind.DISPARITY, 'num_disparities',
                allowed=_SGM_NUM_DISPARITIES),
        ))

    @classmethod
    def unavailable_reason(cls) -> str:
        if not hasattr(cv2, 'cuda'):
            return 'this OpenCV build has no cv2.cuda module'
        try:
            device_count = cv2.cuda.getCudaEnabledDeviceCount()
        except cv2.error as exc:
            return f'could not query CUDA devices: {exc}'
        if device_count <= 0:
            return ('no CUDA-capable devices detected; install an OpenCV '
                    'build with CUDA runtime support')
        missing = [name for name in _REQUIRED_CUDA_FUNCTIONS
                   if not hasattr(cv2.cuda, name)]
        if missing:
            names = ', '.join(f'cv2.cuda.{name}' for name in missing)
            return (f'OpenCV CUDA modules are missing ({names}); install an '
                    'OpenCV build with CUDA and opencv_contrib/cudastereo')
        return ''

    @classmethod
    def is_available(cls) -> bool:
        return cls.unavailable_reason() == ''

    @classmethod
    def preflight_options(cls, plan: PipelinePlan, options: Any) -> None:
        cls.capabilities.require_option(
            StageKind.DISPARITY, 'num_disparities',
            plan.disparity_options.num_disparities)

    def __init__(self, plan: PipelinePlan, geometry: StereoGeometry,
                 options: Any = None):
        reason = self.unavailable_reason()
        if reason:
            raise BackendUnavailable(reason)
        self.preflight_options(plan, options)
        super().__init__(plan, geometry, options)
        disparity_options = plan.disparity_options
        gpu_options = options.opencv_gpu
        mode = self._sgm_mode(gpu_options.mode)
        self.stereo = _cuda_function('createStereoSGM')(
            disparity_options.min_disparity,
            disparity_options.num_disparities,
            gpu_options.p1, gpu_options.p2,
            disparity_options.uniqueness_ratio, mode)
        self.left_map_x = self._upload(geometry.left_map_x)
        self.left_map_y = self._upload(geometry.left_map_y)
        self.right_map_x = self._upload(geometry.right_map_x)
        self.right_map_y = self._upload(geometry.right_map_y)

    @staticmethod
    def _sgm_mode(name: str) -> int:
        modes = {
            'hh4': getattr(cv2, 'StereoSGBM_MODE_HH4', 3),
            'hh': getattr(cv2, 'StereoSGBM_MODE_HH', 1),
        }
        try:
            return modes[name.lower()]
        except KeyError:
            raise ValueError(
                f'unknown opencv_gpu mode {name!r}; use "hh4" or "hh"'
            ) from None

    @staticmethod
    def _upload(array: HostArray) -> cv2.cuda.GpuMat:
        gpu_mat = cv2.cuda.GpuMat()
        gpu_mat.upload(np.ascontiguousarray(array))
        return gpu_mat

    @staticmethod
    def _download_disparity(disp_gpu: cv2.cuda.GpuMat) -> HostArray:
        raw = disp_gpu.download()
        if raw.dtype == np.int16:
            return raw.astype(np.float32) / 16.0
        return raw.astype(np.float32, copy=False)

    def rectify(self, pair: StereoPair) -> StereoPair:
        left_gpu = self._upload(pair.left.data)
        right_gpu = self._upload(pair.right.data)
        remap = _cuda_function('remap')
        left_rect = remap(
            left_gpu, self.left_map_x, self.left_map_y, cv2.INTER_LINEAR)
        right_rect = remap(
            right_gpu, self.right_map_x, self.right_map_y, cv2.INTER_LINEAR)
        left_array = left_rect.download()
        right_array = right_rect.download()
        height, width = left_array.shape[:2]
        return StereoPair(
            Buffer.host(left_array, BufferRole.RECTIFIED_EYE,
                        pair.left.layout.channel_order),
            Buffer.host(right_array, BufferRole.RECTIFIED_EYE,
                        pair.right.layout.channel_order),
            FrameGeometry.identity(width, height),
            pair.spec, pair.sequence, pair.timestamp)

    def _disparity_gpu(self, left_rect: cv2.cuda.GpuMat,
                       right_rect: cv2.cuda.GpuMat) -> cv2.cuda.GpuMat:
        cvt_color = _cuda_function('cvtColor')
        gray_left = (left_rect if left_rect.channels() == 1 else
                     cvt_color(left_rect, cv2.COLOR_BGR2GRAY))
        gray_right = (right_rect if right_rect.channels() == 1 else
                      cvt_color(right_rect, cv2.COLOR_BGR2GRAY))
        return self.stereo.compute(gray_left, gray_right)

    def match(self, pair: StereoPair,
              options: DisparityOptions) -> DisparityFrame:
        left = self._upload(pair.left.data)
        right = self._upload(pair.right.data)
        try:
            disp = self._download_disparity(self._disparity_gpu(left, right))
        except (cv2.error, TypeError):
            gray_left = (pair.left.data if pair.left.data.ndim == 2 else
                         cv2.cvtColor(pair.left.data, cv2.COLOR_BGR2GRAY))
            gray_right = (pair.right.data if pair.right.data.ndim == 2 else
                          cv2.cvtColor(pair.right.data, cv2.COLOR_BGR2GRAY))
            disp = self._download_disparity(self._disparity_gpu(
                self._upload(gray_left), self._upload(gray_right)))
        valid = np.isfinite(disp) & (disp > 0)
        return DisparityFrame(
            Buffer.host(disp, BufferRole.DISPARITY), pair.geometry,
            Buffer.host(valid, BufferRole.VALIDITY))

    def reproject(self, disparity: DisparityFrame,
                  geometry: StereoGeometry) -> PointCloudFrame:
        q_matrix = disparity.effective_q(geometry.Q).astype(np.float32)
        if hasattr(cv2.cuda, 'reprojectImageTo3D'):
            try:
                reproject = _cuda_function('reprojectImageTo3D')
                points = reproject(
                    self._upload(disparity.data.data.astype(np.float32)),
                    q_matrix, dst_cn=3).download()
                valid = (np.isfinite(disparity.data.data) &
                         (disparity.data.data > 0) &
                         np.isfinite(points).all(axis=2))
                if disparity.validity is not None:
                    valid &= disparity.validity.data.astype(bool)
                return PointCloudFrame(
                    Buffer.host(points, BufferRole.POINTS, 'xyz'),
                    disparity.geometry,
                    Buffer.host(valid, BufferRole.VALIDITY))
            except (cv2.error, TypeError):
                pass
        return super().reproject(disparity, geometry)

    def reset(self) -> None:
        super().reset()

    def close(self) -> None:
        self._temporal.clear()
