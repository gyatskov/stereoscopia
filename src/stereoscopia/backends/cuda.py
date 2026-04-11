"""PyTorch CUDA compute backend."""

from __future__ import annotations

import importlib
import math
from typing import Any, ClassVar

import numpy as np

from ..contracts import (BackendCapabilities, Buffer, BufferLayout,
                         BufferRole, CapturedFrame, DenoiseOptions,
                         DisparityFrame, DisparityOptions, FrameGeometry,
                         HostArray, LayoutKind, MedianBlurOptions,
                         MetricDepthFrame, MorphCloseOptions, PipelinePlan,
                         PointCloudFrame, RoiOptions, StageKind,
                         StereoGeometry, StereoPair, TemporalOptions)
from .torch_ops import TorchDenoiser, TorchTemporalFilter
from .base import BackendUnavailable
from .capture import split_capture
from .filtering import ellipse_footprint

_CAPTURE_LAYOUTS = frozenset({'yuyv', 'mono', 'bgr'})
_STAGES = frozenset(StageKind)


def _load_torch() -> Any:
    try:
        return importlib.import_module('torch')
    except (ImportError, OSError) as exc:
        raise BackendUnavailable(
            f'PyTorch with CUDA support is required: {exc}') from exc


def _dtype_name(tensor: Any) -> str:
    return str(tensor.dtype).replace('torch.', '')


class CudaBackend:
    """Stereo pipeline using PyTorch operations on a CUDA device."""

    name: ClassVar[str] = 'pytorch_cuda'
    capabilities: ClassVar[BackendCapabilities] = BackendCapabilities(
        compute=True, presentation=True, stages=_STAGES,
        capture_layouts=_CAPTURE_LAYOUTS,
        notes=('native CUDA/OpenGL preview stays on device',),
        native_outputs=_STAGES, host_export_cost='readback',
        optional_views=frozenset({'left_window', 'right_window'}))

    @classmethod
    def unavailable_reason(cls) -> str:
        try:
            torch = _load_torch()
        except BackendUnavailable as exc:
            return str(exc)
        if getattr(torch.version, 'cuda', None) is None:
            return (f'installed PyTorch build ({torch.__version__}) is '
                    'CPU-only; install a CUDA-enabled PyTorch build')
        try:
            if not torch.cuda.is_available():
                return ('PyTorch is installed, but no CUDA device is '
                        'available; check the CUDA driver')
        except (RuntimeError, OSError) as exc:
            return f'could not initialize PyTorch CUDA: {exc}'
        return ''

    @classmethod
    def is_available(cls) -> bool:
        return cls.unavailable_reason() == ''

    @classmethod
    def resolve_device(cls, options: Any) -> int:
        return 0

    def __init__(self, plan: PipelinePlan, geometry: StereoGeometry,
                 options: Any = None, device: Any = None):
        reason = self.unavailable_reason()
        if reason:
            raise BackendUnavailable(reason)
        self.plan = plan
        self.geometry = geometry
        self.torch = _load_torch()
        self.functional = importlib.import_module('torch.nn.functional')
        if device is None:
            device = self.torch.device('cuda', 0)
        elif isinstance(device, int):
            device = self.torch.device('cuda', device)
        self.device = device
        self.torch.cuda.set_device(self.device)
        self._maps: dict[str, Any] = {
            'left_x': self._upload(geometry.left_map_x.astype(np.float32)),
            'left_y': self._upload(geometry.left_map_y.astype(np.float32)),
            'right_x': self._upload(geometry.right_map_x.astype(np.float32)),
            'right_y': self._upload(geometry.right_map_y.astype(np.float32)),
        }
        self._temporal: dict[str, TorchTemporalFilter] = {}

    def _upload(self, value: HostArray) -> Any:
        tensor = self.torch.from_numpy(np.ascontiguousarray(value))
        if not tensor.is_pinned():
            tensor = tensor.pin_memory()
        return tensor.to(device=self.device, non_blocking=True)

    def _as_device(self, value: Any) -> Any:
        if self.torch.is_tensor(value):
            return value.to(device=self.device)
        return self._upload(np.asarray(value))

    def _buffer(self, tensor: Any, role: BufferRole,
                channel_order: str = 'gray') -> Buffer:
        tensor = tensor.contiguous()
        if tensor.ndim == 2:
            layout = LayoutKind.HW
            channels = 1
            shape = tuple(int(v) for v in tensor.shape)
        elif tensor.ndim == 3:
            layout = LayoutKind.HWC
            channels = int(tensor.shape[2])
            shape = tuple(int(v) for v in tensor.shape)
        else:
            raise ValueError('CUDA buffers must be HW or HWC tensors')
        return Buffer(tensor, BufferLayout(
            shape, _dtype_name(tensor), layout, channels, channel_order,
            role, device='cuda'))

    def _chw(self, buffer: Buffer) -> Any:
        tensor = self._as_device(buffer.data)
        if tensor.ndim == 2:
            tensor = tensor[:, :, None]
        return tensor.permute(2, 0, 1).unsqueeze(0).float()

    def _hwc(self, tensor: Any) -> Any:
        if tensor.ndim == 4:
            tensor = tensor.squeeze(0)
        return tensor.permute(1, 2, 0).contiguous()

    def _sampling_grid(self, map_x: Any, map_y: Any,
                       width: int, height: int) -> Any:
        normalized_x = (2.0 * map_x / max(width - 1, 1)) - 1.0
        normalized_y = (2.0 * map_y / max(height - 1, 1)) - 1.0
        return self.torch.stack(
            (normalized_x, normalized_y), dim=-1).unsqueeze(0)

    def import_capture(self, frame: CapturedFrame) -> StereoPair:
        left, right = split_capture(frame)
        left_tensor = self._upload(left)
        right_tensor = self._upload(right)
        if frame.lease is not None:
            frame.lease.release()
        height, width = left.shape[:2]
        order = frame.buffer.layout.channel_order
        return StereoPair(
            self._buffer(left_tensor, BufferRole.RAW_EYE, order),
            self._buffer(right_tensor, BufferRole.RAW_EYE, order),
            FrameGeometry.identity(width, height),
            frame.spec, frame.sequence, frame.timestamp)

    def import_pair(self, pair: StereoPair) -> StereoPair:
        return StereoPair(
            self._buffer(self._as_device(pair.left.data),
                         BufferRole.RAW_EYE,
                         pair.left.layout.channel_order),
            self._buffer(self._as_device(pair.right.data),
                         BufferRole.RAW_EYE,
                         pair.right.layout.channel_order),
            pair.geometry, pair.spec, pair.sequence, pair.timestamp)

    def capture_host_buffer(self, spec: Any) -> HostArray | None:
        return None

    def rectify(self, pair: StereoPair) -> StereoPair:
        left = self._chw(pair.left)
        right = self._chw(pair.right)
        input_height, input_width = left.shape[-2:]
        left_rect = self.functional.grid_sample(
            left,
            self._sampling_grid(
                self._maps['left_x'], self._maps['left_y'],
                input_width, input_height),
            mode='bilinear', padding_mode='zeros', align_corners=True)
        right_rect = self.functional.grid_sample(
            right,
            self._sampling_grid(
                self._maps['right_x'], self._maps['right_y'],
                input_width, input_height),
            mode='bilinear', padding_mode='zeros', align_corners=True)
        left_hwc = self._hwc(left_rect)
        right_hwc = self._hwc(right_rect)
        dtype = self._as_device(pair.left.data).dtype
        if not dtype.is_floating_point:
            left_hwc = left_hwc.round().clamp(0, 255).to(dtype)
            right_hwc = right_hwc.round().clamp(0, 255).to(dtype)
        height, width = left_hwc.shape[:2]
        order = pair.left.layout.channel_order
        return StereoPair(
            self._buffer(left_hwc, BufferRole.RECTIFIED_EYE, order),
            self._buffer(right_hwc, BufferRole.RECTIFIED_EYE, order),
            FrameGeometry.identity(width, height),
            pair.spec, pair.sequence, pair.timestamp)

    def resize_pair(self, pair: StereoPair, width: int,
                    height: int) -> StereoPair:
        mode = 'area' if width < pair.geometry.width else 'bilinear'
        return StereoPair(
            self._resize(pair.left, width, height, mode),
            self._resize(pair.right, width, height, mode),
            pair.geometry.rescaled(width, height),
            pair.spec, pair.sequence, pair.timestamp)

    def _resize(self, buffer: Buffer, width: int, height: int,
                mode: str = 'bilinear') -> Buffer:
        if (width, height) == buffer.extent:
            return buffer
        tensor = self._as_device(buffer.data)
        original_ndim = tensor.ndim
        if tensor.ndim == 2:
            tensor = tensor[:, :, None]
        channels_first = tensor.permute(2, 0, 1).unsqueeze(0).float()
        if mode == 'area':
            resized = self.functional.interpolate(
                channels_first, size=(height, width), mode='area')
        elif mode == 'nearest':
            resized = self.functional.interpolate(
                channels_first, size=(height, width), mode='nearest')
        else:
            resized = self.functional.interpolate(
                channels_first, size=(height, width), mode='bilinear',
                align_corners=False)
        output = self._hwc(resized)
        if original_ndim == 2:
            output = output[:, :, 0]
        if tensor.dtype == self.torch.bool:
            output = output >= 0.5
        elif not tensor.dtype.is_floating_point:
            output = output.round().clamp(0, 255).to(tensor.dtype)
        return self._buffer(output, buffer.layout.role,
                            buffer.layout.channel_order)

    def resize_disparity(self, disparity: DisparityFrame, width: int,
                         height: int) -> DisparityFrame:
        scale = width / disparity.geometry.width
        data = self._resize(disparity.data, width, height)
        data = Buffer(data.data * scale, data.layout)
        return DisparityFrame(
            data, disparity.geometry.rescaled(width, height, scale),
            self.validity_mask(data))

    def resize_buffer(self, buffer: Buffer, width: int,
                      height: int) -> Buffer:
        return self._resize(buffer, width, height)

    def crop(self, buffer: Buffer, top: int, left: int,
             right: int, bottom: int) -> Buffer:
        tensor = self._as_device(buffer.data)
        height, width = buffer.extent[1], buffer.extent[0]
        data = tensor[top:height - bottom, left:width - right]
        return self._buffer(data, buffer.layout.role,
                            buffer.layout.channel_order)

    def denoise(self, buffer: Buffer, options: DenoiseOptions) -> Buffer:
        if not options.enabled:
            return buffer
        denoiser = TorchDenoiser(
            {'enabled': True, 'h': options.h, 'h_color': options.h_color,
             'template_window_size': options.template_window_size,
             'search_window_size': options.search_window_size},
            self.torch, self.functional)
        tensor = self._as_device(buffer.data)
        original_dtype = tensor.dtype
        if tensor.ndim == 2:
            result = denoiser.apply(tensor.float()[None, None])[0, 0]
        else:
            result = denoiser.apply(tensor.float().unsqueeze(0))[0]
        if not original_dtype.is_floating_point:
            result = result.round().clamp(0, 255).to(original_dtype)
        return self._buffer(result, buffer.layout.role,
                            buffer.layout.channel_order)

    def median_blur(self, buffer: Buffer,
                    options: MedianBlurOptions) -> Buffer:
        if not options.enabled:
            return buffer
        tensor = self._as_device(buffer.data)
        size = options.ksize
        radius = size // 2
        if tensor.ndim == 2:
            planes = tensor[None, None].float()
        else:
            planes = tensor.permute(2, 0, 1)[None].float()
        padded = self.functional.pad(
            planes, (radius, radius, radius, radius), mode='replicate')
        patches = self.functional.unfold(padded, kernel_size=size)
        result = patches.median(dim=1).values
        shape = tensor.shape
        if tensor.ndim == 2:
            result = result[0].reshape(shape[0], shape[1])
        else:
            result = result[0].reshape(
                shape[2], shape[0], shape[1]).permute(1, 2, 0)
        if not tensor.dtype.is_floating_point:
            result = result.round().clamp(0, 255).to(tensor.dtype)
        return self._buffer(result, buffer.layout.role,
                            buffer.layout.channel_order)

    def _morph(self, tensor: Any, size: int, iterations: int) -> Any:
        kernel = self._upload(ellipse_footprint(size))
        kernel = kernel.flatten().view(1, -1, 1)
        anchor = size // 2
        before = anchor
        after = size - 1 - anchor
        for _ in range(iterations):
            padded = self.functional.pad(
                tensor[None, None], (before, after, before, after),
                mode='replicate')
            patches = self.functional.unfold(padded, kernel_size=size)
            tensor = patches.masked_fill(~kernel, -float('inf')).max(
                dim=1).values.view_as(tensor)
        for _ in range(iterations):
            padded = self.functional.pad(
                tensor[None, None], (before, after, before, after),
                mode='replicate')
            patches = self.functional.unfold(padded, kernel_size=size)
            tensor = patches.masked_fill(~kernel, float('inf')).min(
                dim=1).values.view_as(tensor)
        return tensor

    def validity_mask(self, buffer: Buffer) -> Buffer:
        data = self._as_device(buffer.data)
        valid = self.torch.isfinite(data) & (data > 0)
        return self._buffer(valid, BufferRole.VALIDITY)

    def morph_close(self, disparity: DisparityFrame,
                    options: MorphCloseOptions) -> DisparityFrame:
        if not options.enabled:
            return disparity
        tensor = self._as_device(disparity.data.data).float()
        result = self._morph(tensor, options.kernel_size, options.iterations)
        buffer = self._buffer(result, BufferRole.DISPARITY)
        return DisparityFrame(
            buffer, disparity.geometry, self.validity_mask(buffer))

    def temporal(self, stage_id: str, disparity: DisparityFrame,
                 options: TemporalOptions) -> DisparityFrame:
        if not options.enabled:
            return disparity
        filter_ = self._temporal.get(stage_id)
        if filter_ is None or filter_.cfg != {
                'enabled': True, 'method': options.method,
                'alpha': options.alpha, 'window': options.window}:
            filter_ = TorchTemporalFilter({
                'enabled': True, 'method': options.method,
                'alpha': options.alpha, 'window': options.window},
                self.torch)
            self._temporal[stage_id] = filter_
        result = filter_.apply(
            self._as_device(disparity.data.data).float(),
            disparity.geometry.signature)
        buffer = self._buffer(result, BufferRole.DISPARITY)
        return DisparityFrame(
            buffer, disparity.geometry, self.validity_mask(buffer))

    def filter_points(self, points: PointCloudFrame,
                      options: RoiOptions) -> PointCloudFrame:
        if not options.enabled:
            return points
        data = self._as_device(points.data.data)
        valid = self.torch.isfinite(data).all(dim=2)
        minimum = self.torch.tensor(
            options.min, device=self.device, dtype=data.dtype)
        maximum = self.torch.tensor(
            options.max, device=self.device, dtype=data.dtype)
        valid &= ((data >= minimum) & (data <= maximum)).all(dim=2)
        if points.validity is not None:
            valid &= self._as_device(points.validity.data).bool()
        return PointCloudFrame(
            points.data, points.geometry,
            self._buffer(valid, BufferRole.VALIDITY))

    def _gray(self, tensor: Any, channel_order: str = 'bgr') -> Any:
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(2)
        if tensor.shape[2] == 1:
            return tensor[:, :, 0:1]
        coefficients = ([0.114, 0.587, 0.299] if channel_order == 'bgr'
                        else [0.299, 0.587, 0.114])
        weights = self.torch.tensor(
            coefficients, device=self.device,
            dtype=tensor.dtype).view(1, 1, 3)
        return (tensor * weights).sum(dim=2, keepdim=True)

    def _match_pair(self, left: Any, right: Any, options: DisparityOptions,
                    channel_order: str = 'bgr') -> tuple[Any, Any]:
        left_gray = self._gray(left, channel_order)
        right_gray = self._gray(right, channel_order)
        height, width = left_gray.shape[:2]
        radius = options.block_size // 2
        x = self.torch.arange(
            width, device=self.device).view(1, 1, 1, width)
        y = self.torch.arange(
            height, device=self.device).view(1, 1, height, 1)
        left_b = left_gray.permute(2, 0, 1).unsqueeze(0)
        right_b = right_gray.permute(2, 0, 1).unsqueeze(0)
        costs = []
        for disparity in range(
                options.min_disparity,
                options.min_disparity + options.num_disparities):
            shifted = self.torch.roll(
                right_b, shifts=disparity, dims=3)
            difference = (left_b - shifted).abs()
            cost = self.functional.avg_pool2d(
                difference, options.block_size, stride=1, padding=radius,
                count_include_pad=False)
            valid = ((x >= radius) & (x < width - radius) &
                     (x - disparity >= radius) &
                     (x - disparity < width - radius) &
                     (y >= radius) & (y < height - radius))
            costs.append(cost.masked_fill(~valid, float('inf')))
        cost_volume = self.torch.cat(costs, dim=1)
        best_cost, best_index = cost_volume.min(dim=1)
        if options.num_disparities > 1 and options.uniqueness_ratio > 0:
            second_cost = cost_volume.topk(
                2, dim=1, largest=False).values[:, 1]
            unique = ((second_cost - best_cost) * 100.0 >
                      best_cost * options.uniqueness_ratio)
        else:
            unique = self.torch.ones_like(best_cost, dtype=self.torch.bool)
        disparity = (best_index.to(self.torch.float32) +
                     float(options.min_disparity))[0]
        valid = (self.torch.isfinite(best_cost) & unique)[0]
        disparity = disparity.masked_fill(~valid, 0.0)
        return disparity, valid

    def _lr_consistency(self, disparity: Any, reverse_disparity: Any,
                        tolerance: float = 1.0) -> Any:
        """Left-right consistency check.

        For each valid left pixel (u, v) with disparity d, sample the
        right-to-left disparity at (u - d, v) and invalidate when the two
        disagree by more than ``tolerance``.
        """
        height, width = disparity.shape
        device = disparity.device
        u_grid = self.torch.arange(
            width, device=device).view(1, width).expand(height, width)
        v_grid = self.torch.arange(
            height, device=device).view(height, 1).expand(height, width)
        sample_x = u_grid - disparity
        sample_y = v_grid
        norm_x = 2.0 * sample_x / max(width - 1, 1) - 1.0
        norm_y = 2.0 * sample_y / max(height - 1, 1) - 1.0
        grid = self.torch.stack((norm_x, norm_y), dim=-1).unsqueeze(0)
        sampled = self.functional.grid_sample(
            reverse_disparity.unsqueeze(0).unsqueeze(0), grid,
            mode='nearest', padding_mode='zeros', align_corners=True).squeeze()
        consistent = (sampled > 0) & (sampled.sub(disparity).abs() <= tolerance)
        return consistent

    def _speckle_filter(self, disparity: Any, valid: Any,
                        window_size: int, speckle_range: float) -> Any:
        """Remove small connected regions of valid disparity pixels."""
        if window_size <= 1:
            return valid
        kernel = max(1, int(window_size))
        if kernel % 2 == 0:
            kernel += 1
        padding = kernel // 2
        valid_float = valid.float().unsqueeze(0).unsqueeze(0)
        neighbor_count = self.functional.avg_pool2d(
            valid_float, kernel, stride=1, padding=padding,
            count_include_pad=False) * float(kernel * kernel)
        min_neighbors = max(1.0, float(kernel * kernel) * 0.25)
        speckle_valid = neighbor_count.squeeze() >= min_neighbors
        return valid & speckle_valid

    def match(self, pair: StereoPair,
              options: DisparityOptions) -> DisparityFrame:
        left = self._as_device(pair.left.data).float()
        right = self._as_device(pair.right.data).float()
        disparity, valid = self._match_pair(
            left, right, options, pair.left.layout.channel_order)
        # Left-right consistency check: invalidate pixels whose match does
        # not agree when computed in the opposite direction.  The reverse
        # pass uses horizontally flipped images so that disparity is
        # measured as I_R(u, v) ~= I_L(u + d, v) (the standard convention).
        if options.num_disparities > 1:
            left_flip = left.flip(dims=(1,))
            right_flip = right.flip(dims=(1,))
            reverse_disparity, reverse_valid = self._match_pair(
                right_flip, left_flip, options, pair.right.layout.channel_order)
            reverse_disparity = reverse_disparity.flip(dims=(-1,))
            reverse_valid = reverse_valid.flip(dims=(-1,))
            consistent = self._lr_consistency(
                disparity, reverse_disparity, tolerance=1.0)
            valid = valid & consistent & reverse_valid
        # Speckle filter: remove small isolated regions of valid disparity.
        if options.speckle_window_size > 0:
            valid = self._speckle_filter(
                disparity, valid, options.speckle_window_size,
                float(options.speckle_range))
        valid = valid & self.torch.isfinite(disparity) & (disparity > 0)
        disparity = disparity.masked_fill(~valid, 0.0)
        return DisparityFrame(
            self._buffer(disparity, BufferRole.DISPARITY),
            pair.geometry,
            self._buffer(valid, BufferRole.VALIDITY))

    def metric_depth(self, disparity: DisparityFrame,
                     geometry: StereoGeometry) -> MetricDepthFrame:
        data = self._as_device(disparity.data.data).float()
        q_matrix = self.torch.as_tensor(
            disparity.effective_q(geometry.Q), device=self.device,
            dtype=self.torch.float32)
        height, width = data.shape
        grid_y, grid_x = self.torch.meshgrid(
            self.torch.arange(
                height, device=self.device, dtype=self.torch.float32),
            self.torch.arange(
                width, device=self.device, dtype=self.torch.float32),
            indexing='ij')
        numerator = (q_matrix[2, 0] * grid_x + q_matrix[2, 1] * grid_y +
                     q_matrix[2, 2] * data + q_matrix[2, 3])
        denominator = (q_matrix[3, 0] * grid_x +
                       q_matrix[3, 1] * grid_y +
                       q_matrix[3, 2] * data + q_matrix[3, 3])
        depth = numerator / denominator
        valid = (self.torch.isfinite(data) & (data > 0) &
                 self.torch.isfinite(depth) & (depth > 0))
        if disparity.validity is not None:
            valid &= self._as_device(disparity.validity.data).bool()
        depth = self.torch.where(
            valid, depth, self.torch.zeros_like(depth))
        return MetricDepthFrame(
            self._buffer(depth, BufferRole.DEPTH), disparity.geometry,
            self._buffer(valid, BufferRole.VALIDITY))

    def reproject(self, disparity: DisparityFrame,
                  geometry: StereoGeometry) -> PointCloudFrame:
        data = self._as_device(disparity.data.data).float()
        q_matrix = self.torch.as_tensor(
            disparity.effective_q(geometry.Q), device=self.device,
            dtype=self.torch.float32)
        height, width = data.shape
        grid_y, grid_x = self.torch.meshgrid(
            self.torch.arange(
                height, device=self.device, dtype=self.torch.float32),
            self.torch.arange(
                width, device=self.device, dtype=self.torch.float32),
            indexing='ij')
        homogeneous = self.torch.stack(
            (grid_x, grid_y, data, self.torch.ones_like(data)), dim=-1)
        projected = homogeneous @ q_matrix.T
        points = projected[..., :3] / projected[..., 3:4]
        valid = (self.torch.isfinite(data) & (data > 0) &
                 self.torch.isfinite(points).all(dim=2))
        if disparity.validity is not None:
            valid &= self._as_device(disparity.validity.data).bool()
        return PointCloudFrame(
            self._buffer(points, BufferRole.POINTS, 'xyz'),
            disparity.geometry,
            self._buffer(valid, BufferRole.VALIDITY))

    def export_host(self, buffer: Buffer,
                    color_order: str | None = None) -> HostArray:
        tensor = self._as_device(buffer.data).detach().cpu()
        array = tensor.numpy()
        if buffer.layout.channels == 1 and array.ndim == 3:
            array = array[..., 0]
        if (color_order is not None and array.ndim == 3 and
                array.shape[2] >= 3):
            current = buffer.layout.channel_order
            if {current, color_order} == {'bgr', 'rgb'}:
                array = array[..., ::-1]
        return np.ascontiguousarray(array).copy()

    def _colorize(self, values: Any, mode: str) -> Any:
        if mode == 'grayscale':
            red = green = blue = values
        elif mode == 'heatmap':
            red = (1.5 - (4.0 * values - 3.0).abs()).clamp(0, 1)
            green = (1.5 - (4.0 * values - 2.0).abs()).clamp(0, 1)
            blue = (1.5 - (4.0 * values - 1.0).abs()).clamp(0, 1)
        else:
            raise ValueError(f'unsupported display mode: {mode}')
        return (self.torch.stack((red, green, blue), dim=-1) * 255.0).round()

    def render_image(self, buffer: Buffer, mode: str) -> Buffer:
        tensor = self._as_device(buffer.data).float()
        if tensor.ndim == 2:
            tensor = tensor[:, :, None]
        if tensor.shape[2] == 2:
            tensor = tensor[:, :, :1]
        if mode == 'rgb' and tensor.shape[2] >= 3:
            image = tensor[:, :, :3]
            if buffer.layout.channel_order == 'bgr':
                image = image.flip(dims=(2,))
            image = image.clamp(0, 255).to(self.torch.uint8)
        else:
            if tensor.shape[2] == 3:
                tensor = self._gray(tensor, buffer.layout.channel_order)
            values = tensor[:, :, 0] / 255.0
            if mode == 'rgb':
                mode = 'grayscale'
            image = self._colorize(values.clamp(0, 1), mode).to(
                self.torch.uint8)
        return self._buffer(image, BufferRole.DISPLAY, 'rgb')

    def render_disparity(self, frame: DisparityFrame, mode: str,
                         color: Buffer | None = None) -> Buffer:
        data = self._as_device(frame.data.data).float()
        valid = self.torch.isfinite(data) & (data > 0)
        if valid.any():
            minimum = data.masked_fill(~valid, float('inf')).min()
            maximum = data.masked_fill(~valid, float('-inf')).max()
            span = maximum - minimum
            normalized = self.torch.where(
                valid & (span > 0), (data - minimum) / span.clamp_min(1e-12),
                self.torch.zeros_like(data))
        else:
            normalized = self.torch.zeros_like(data)
        if mode == 'color':
            if color is None:
                raise ValueError(
                    'disparity.display=color requires an input color image')
            source = self._point_cloud_source(
                color, data.shape[1], data.shape[0]).float()
            image = (source * normalized.unsqueeze(-1)).round().clamp(
                0, 255).to(self.torch.uint8)
            image = image.masked_fill(~valid.unsqueeze(-1), 0)
            channel_order = color.layout.channel_order
            if channel_order == 'bgr':
                image = image.flip(dims=(-1,))
            return self._buffer(image, BufferRole.DISPLAY, channel_order)
        image = self._colorize(normalized, mode).to(self.torch.uint8)
        image = image.masked_fill(~valid.unsqueeze(-1), 0)
        return self._buffer(image, BufferRole.DISPLAY, 'rgb')

    def render_depth(self, frame: MetricDepthFrame, max_depth: float,
                     mode: str, color: Buffer | None = None) -> Buffer:
        if max_depth <= 0:
            raise ValueError('depth.max_depth must be positive')
        depth = self._as_device(frame.data.data).float()
        valid = self.torch.isfinite(depth) & (depth > 0) & (
            depth <= max_depth)
        normalized = self.torch.where(
            valid, 1.0 - depth / max_depth,
            self.torch.zeros_like(depth))
        if mode == 'color':
            if color is None:
                raise ValueError(
                    'depth.display=color requires an input color image')
            source = self._point_cloud_source(
                color, depth.shape[1], depth.shape[0]).float()
            image = (source * normalized.unsqueeze(-1)).round().clamp(
                0, 255).to(self.torch.uint8)
            image = image.masked_fill(~valid.unsqueeze(-1), 0)
            channel_order = color.layout.channel_order
            if channel_order == 'bgr':
                image = image.flip(dims=(-1,))
            return self._buffer(image, BufferRole.DISPLAY, channel_order)
        image = self._colorize(normalized, mode).to(self.torch.uint8)
        image = image.masked_fill(~valid.unsqueeze(-1), 0)
        return self._buffer(image, BufferRole.DISPLAY, 'rgb')

    def render_pointcloud(self, frame: PointCloudFrame,
                          viewer: Any) -> Buffer:
        cfg = viewer.cfg
        state = viewer.state
        points = self._as_device(frame.data.data).float()[..., :3]
        height, width = points.shape[:2]
        stride = max(1, int(cfg['stride']))
        sampled = points[::stride, ::stride].contiguous()

        valid = self.torch.isfinite(sampled).all(dim=2)
        valid &= sampled[:, :, 2] > 0
        max_depth = float(cfg['max_depth'])
        if max_depth > 0:
            valid &= sampled[:, :, 2] < max_depth
        if frame.validity is not None:
            validity = self._as_device(frame.validity.data).bool()
            valid &= validity[::stride, ::stride]
        for minimum, maximum in getattr(viewer, 'roi_bounds', ()):
            lower = self.torch.as_tensor(
                minimum, device=self.device, dtype=sampled.dtype)
            upper = self.torch.as_tensor(
                maximum, device=self.device, dtype=sampled.dtype)
            valid &= ((sampled >= lower) & (sampled <= upper)).all(dim=2)

        yaw = float(state.yaw)
        pitch = float(state.pitch)
        distance = float(state.distance)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        x = cy * sampled[:, :, 0] + sy * sampled[:, :, 2]
        z = -sy * sampled[:, :, 0] + cy * sampled[:, :, 2]
        camera_x = x
        camera_y = cp * sampled[:, :, 1] - sp * z
        camera_z = sp * sampled[:, :, 1] + cp * z + distance
        valid &= (self.torch.isfinite(camera_x) &
                  self.torch.isfinite(camera_y) &
                  self.torch.isfinite(camera_z) & (camera_z > 0.05))

        background = self.torch.as_tensor(
            [int(value) for value in cfg['background']],
            device=self.device, dtype=self.torch.uint8).flip(0)
        canvas = background.expand(height * width, 3).clone()
        indices = self.torch.nonzero(valid, as_tuple=False)
        if indices.numel():
            rows, columns = indices[:, 0], indices[:, 1]
            depth = camera_z[rows, columns]
            focal = 0.5 * width / math.tan(
                math.radians(float(cfg['fov_deg'])) / 2.0)
            u = self.torch.round(
                0.5 * width +
                focal * camera_x[rows, columns] / depth).long()
            v = self.torch.round(
                0.5 * height +
                focal * camera_y[rows, columns] / depth).long()
            colors = self._point_cloud_source(
                getattr(viewer, 'source', None),
                width, height)[rows * stride, columns * stride]
            point_ids = self.torch.arange(
                indices.shape[0], device=self.device, dtype=self.torch.int64)
            depth_bits = depth.view(self.torch.int32).to(self.torch.int64)
            keys = (depth_bits << 32) | point_ids
            z_buffer = self.torch.full(
                (height * width,), self.torch.iinfo(self.torch.int64).max,
                dtype=self.torch.int64, device=self.device)
            radius = max(0, int(cfg['point_size']) // 2)
            offsets = [(ox, oy) for oy in range(-radius, radius + 1)
                       for ox in range(-radius, radius + 1)]
            for ox, oy in offsets:
                xx = u + ox
                yy = v + oy
                inside = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
                pixels = yy[inside] * width + xx[inside]
                z_buffer.scatter_reduce_(
                    0, pixels, keys[inside], reduce='amin', include_self=True)
            for ox, oy in offsets:
                xx = u + ox
                yy = v + oy
                inside = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
                pixels = yy[inside] * width + xx[inside]
                winning = keys[inside] == z_buffer[pixels]
                canvas.index_put_(
                    (pixels[winning],), colors[inside][winning])
        return self._buffer(
            canvas.view(height, width, 3), BufferRole.DISPLAY, 'rgb')

    def _point_cloud_source(self, source: Any, width: int,
                            height: int) -> Any:
        if isinstance(source, Buffer):
            image = self.render_image(source, 'rgb').data
            if image.shape[:2] != (height, width):
                image = self._resize(
                    self._buffer(image, BufferRole.DISPLAY, 'rgb'),
                    width, height).data
        else:
            image = self.torch.zeros(
                (height, width, 3), dtype=self.torch.uint8,
                device=self.device)
        return image

    def reset(self) -> None:
        self._temporal.clear()

    def synchronize(self) -> None:
        self.torch.cuda.synchronize(self.device)

    def close(self) -> None:
        self._temporal.clear()
