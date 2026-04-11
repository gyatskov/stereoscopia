"""Neutral data contracts shared by the host and every backend.

This module must not import GPU, GUI or host orchestration code.  It only
describes immutable pipeline policy, frame payload descriptors and geometry so
that the application can reason about results without knowing how a backend
stores them.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Callable, Mapping, Protocol, cast, runtime_checkable

import numpy as np
from numpy.typing import NDArray

HostArray = NDArray[Any]
Array = HostArray

DEFAULT_TEMPLATE_WINDOW = 7
DEFAULT_SEARCH_WINDOW = 21
DEFAULT_NUM_DISPARITIES = 64
DEFAULT_BLOCK_SIZE = 7


class SignalKind(str, Enum):
    IMAGE = 'image'
    DISPARITY = 'disparity'
    DEPTH = 'depth'
    POINTCLOUD = 'pointcloud'


class StageKind(str, Enum):
    CAPTURE = 'capture'
    DENOISING = 'denoising'
    DOWNSAMPLE = 'downsample'
    DISPARITY = 'disparity'
    UPSAMPLE = 'upsample'
    MEDIAN_BLUR = 'median_blur'
    MORPH_CLOSE = 'morph_close'
    TEMPORAL = 'temporal'
    DEPTH = 'depth'
    ROI = 'roi'


class BufferRole(str, Enum):
    RAW_EYE = 'raw-eye'
    RECTIFIED_EYE = 'rectified-eye'
    ALIGNED_COLOR = 'aligned-color'
    DISPARITY = 'disparity'
    DEPTH = 'depth'
    POINTS = 'points'
    VALIDITY = 'validity'
    DISPLAY = 'display'


class LayoutKind(str, Enum):
    HW = 'hw'
    HWC = 'hwc'
    CHW = 'chw'


@dataclass(frozen=True)
class BufferLayout:
    """Logical description of a native or host buffer.

    ``shape`` and ``dtype`` describe the logical payload.  ``storage_shape``
    records padding or extra native lanes when they differ from the logical
    shape.  ``device`` identifies the storage domain without exposing backend
    internals.
    """

    shape: tuple[int, ...]
    dtype: str
    layout: LayoutKind
    channels: int
    channel_order: str
    role: BufferRole
    device: str = 'host'
    storage_shape: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not self.shape or any(int(value) <= 0 for value in self.shape):
            raise ValueError('buffer shape must contain positive dimensions')
        if self.channels <= 0:
            raise ValueError('buffer channels must be positive')
        if self.storage_shape is not None and any(
                int(value) <= 0 for value in self.storage_shape):
            raise ValueError(
                'buffer storage shape must contain positive dimensions')


@dataclass(frozen=True)
class Buffer:
    """Payload plus its declared logical meaning."""

    data: Any
    layout: BufferLayout
    owner: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.layout, BufferLayout):
            raise TypeError('buffer layout must be a BufferLayout')

    @classmethod
    def host(
            cls, array: HostArray, role: BufferRole,
            channel_order: str = 'gray') -> 'Buffer':
        array = np.asarray(array)
        if array.ndim == 2:
            layout = LayoutKind.HW
            channels = 1
        elif array.ndim == 3:
            layout = LayoutKind.HWC
            channels = int(array.shape[2])
        else:
            raise ValueError('host buffers must be HW or HWC arrays')
        return cls(array, BufferLayout(
            tuple(int(value) for value in array.shape), array.dtype.name,
            layout, channels, channel_order, role))

    @property
    def shape(self) -> tuple[int, ...]:
        return self.layout.shape

    @property
    def extent(self) -> tuple[int, int]:
        if self.layout.layout == LayoutKind.CHW:
            height, width = self.layout.shape[-2:]
        else:
            height, width = self.layout.shape[:2]
        return int(width), int(height)

    def with_role(self, role: BufferRole) -> 'Buffer':
        return Buffer(self.data, replace(self.layout, role=role), self.owner)


@dataclass(frozen=True)
class CaptureSpec:
    """Negotiated capture format and validated logical layout."""

    width: int
    height: int
    fps: float
    fourcc: str
    layout: str
    eye_width: int
    eye_height: int
    channels: int = 1
    raw_shape: tuple[int, ...] | None = None
    requested_fourcc: str | None = None
    adapter: str | None = None

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError('capture dimensions must be positive')
        if self.eye_width <= 0 or self.eye_height <= 0:
            raise ValueError('capture eye dimensions must be positive')
        if self.channels <= 0:
            raise ValueError('capture channels must be positive')
        if self.raw_shape is not None and (
                not self.raw_shape or
                any(int(value) <= 0 for value in self.raw_shape)):
            raise ValueError(
                'capture raw shape must contain positive dimensions')
        if self.requested_fourcc is not None and not self.requested_fourcc:
            raise ValueError('capture requested fourcc must not be empty')
        if self.adapter is not None and not self.adapter:
            raise ValueError('capture adapter must not be empty')


class CaptureLease:
    """Ownership token for a reusable capture allocation."""

    def __init__(self, release: Callable[[], None]):
        self._release = release
        self._lock = threading.Lock()
        self.released = False

    def release(self) -> None:
        with self._lock:
            if self.released:
                return
            self.released = True
            callback = self._release
            self._release = lambda: None
        callback()

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


@dataclass(frozen=True)
class CapturedFrame:
    spec: CaptureSpec
    buffer: Buffer
    sequence: int = 0
    timestamp: float = 0.0
    lease: CaptureLease | None = None


@runtime_checkable
class CameraSource(Protocol):
    spec: CaptureSpec

    def read(self) -> CapturedFrame | None:
        ...

    def release(self) -> None:
        ...


@dataclass(frozen=True)
class StereoGeometry:
    left_map_x: HostArray
    left_map_y: HostArray
    right_map_x: HostArray
    right_map_y: HostArray
    Q: HostArray
    focal_length_px: float
    baseline_m: float

    @property
    def image_size(self) -> tuple[int, int]:
        height, width = self.left_map_x.shape[:2]
        return int(width), int(height)


@dataclass(frozen=True)
class FrameGeometry:
    """Mapping from local frame coordinates into full rectified coordinates.

    ``transform`` maps ``(x, y, disparity, 1)`` in the local grid to the
    calibrated rectified grid.  Composing an effective ``Q`` matrix yields
    ``base_Q @ transform``.
    """

    width: int
    height: int
    transform: HostArray

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError('frame geometry dimensions must be positive')
        transform = np.asarray(self.transform, dtype=np.float64)
        if transform.shape != (4, 4):
            raise ValueError('frame geometry transform must be 4x4')
        object.__setattr__(self, 'transform', transform)

    @classmethod
    def identity(cls, width: int, height: int) -> 'FrameGeometry':
        return cls(width, height, np.eye(4, dtype=np.float64))

    @property
    def signature(self) -> tuple[int, int, bytes]:
        return (self.width, self.height, self.transform.tobytes())

    def effective_q(self, base_q: HostArray) -> HostArray:
        base = np.asarray(base_q, dtype=np.float64)
        if base.shape != (4, 4):
            raise ValueError('calibration Q must be 4x4')
        return base @ self.transform

    def translated(
            self, left: int, top: int,
            width: int | None = None, height: int | None = None
            ) -> 'FrameGeometry':
        if left < 0 or top < 0:
            raise ValueError('crop offsets must be nonnegative')
        new_width = self.width - left if width is None else width
        new_height = self.height - top if height is None else height
        if new_width <= 0 or new_height <= 0:
            raise ValueError('crop leaves an empty frame')
        translation = np.eye(4, dtype=np.float64)
        translation[0, 3] = left
        translation[1, 3] = top
        return FrameGeometry(
            new_width, new_height, self.transform @ translation)

    def rescaled(
            self, width: int, height: int,
            disparity_scale: float | None = None) -> 'FrameGeometry':
        if width <= 0 or height <= 0:
            raise ValueError('rescaled dimensions must be positive')
        scale_x = width / self.width
        scale_y = height / self.height
        scale_d = scale_x if disparity_scale is None else disparity_scale
        if scale_x <= 0 or scale_y <= 0 or scale_d <= 0:
            raise ValueError('rescale factors must be positive')
        inverse = np.diag(
            [1.0 / scale_x, 1.0 / scale_y, 1.0 / scale_d, 1.0])
        return FrameGeometry(width, height, self.transform @ inverse)


@dataclass(frozen=True)
class StereoPair:
    left: Buffer
    right: Buffer
    geometry: FrameGeometry
    spec: CaptureSpec | None = None
    sequence: int = 0
    timestamp: float = 0.0

    def __post_init__(self) -> None:
        if self.left.extent != self.right.extent:
            raise ValueError('stereo pair eye extents must match')
        if self.left.extent != (self.geometry.width, self.geometry.height):
            raise ValueError('stereo pair geometry must match eye extent')


@dataclass(frozen=True)
class DisparityFrame:
    data: Buffer
    geometry: FrameGeometry
    validity: Buffer | None = None

    def __post_init__(self) -> None:
        if self.data.extent != (self.geometry.width, self.geometry.height):
            raise ValueError('disparity geometry must match data extent')

    def effective_q(self, base_q: HostArray) -> HostArray:
        return self.geometry.effective_q(base_q)

    def with_data(self, data: Buffer) -> 'DisparityFrame':
        return replace(self, data=data)

    def with_geometry(self, geometry: FrameGeometry) -> 'DisparityFrame':
        return replace(self, geometry=geometry)

    def translated(self, left: int, top: int,
                   validity: Buffer | None = None) -> 'DisparityFrame':
        return DisparityFrame(
            self.data, self.geometry.translated(left, top), validity)

    def rescaled(self, width: int, height: int, data: Buffer,
                 disparity_scale: float | None = None,
                 validity: Buffer | None = None) -> 'DisparityFrame':
        return DisparityFrame(
            data, self.geometry.rescaled(width, height, disparity_scale),
            validity)


@dataclass(frozen=True)
class MetricDepthFrame:
    data: Buffer
    geometry: FrameGeometry
    validity: Buffer | None = None

    def __post_init__(self) -> None:
        if self.data.extent != (self.geometry.width, self.geometry.height):
            raise ValueError('depth geometry must match data extent')


@dataclass(frozen=True)
class PointCloudFrame:
    data: Buffer
    geometry: FrameGeometry
    validity: Buffer | None = None

    def __post_init__(self) -> None:
        if self.data.extent != (self.geometry.width, self.geometry.height):
            raise ValueError('point geometry must match data extent')
        if self.data.layout.channels < 3:
            raise ValueError('point buffers must carry at least XYZ channels')


@dataclass(frozen=True)
class StereoResult:
    left: Buffer
    right: Buffer
    left_rect: Buffer
    right_rect: Buffer
    color: Buffer
    disparity: DisparityFrame
    depth: MetricDepthFrame | None = None
    points: PointCloudFrame | None = None


@dataclass(frozen=True)
class DenoiseOptions:
    enabled: bool = False
    h: float = 3.0
    h_color: float = 3.0
    template_window_size: int = DEFAULT_TEMPLATE_WINDOW
    search_window_size: int = DEFAULT_SEARCH_WINDOW

    def __post_init__(self) -> None:
        if self.template_window_size <= 0 or (
                self.template_window_size % 2 == 0):
            raise ValueError(
                'denoising.template_window_size must be a positive odd number')
        if self.search_window_size <= 0:
            raise ValueError(
                'denoising.search_window_size must be positive')
        if self.h < 0 or self.h_color < 0:
            raise ValueError('denoising filter strengths must be nonnegative')


@dataclass(frozen=True)
class DownsampleOptions:
    enabled: bool = False
    scale: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 < self.scale < 1.0:
            raise ValueError('downsample.scale must be between 0 and 1')


@dataclass(frozen=True)
class DisparityOptions:
    window: str = 'disparity'
    display: str = 'heatmap'
    min_disparity: int = 0
    num_disparities: int = DEFAULT_NUM_DISPARITIES
    block_size: int = DEFAULT_BLOCK_SIZE
    uniqueness_ratio: int = 10
    luma_prefilter: str = 'none'
    speckle_window_size: int = 100
    speckle_range: int = 2
    disp12_max_diff: int = 1

    def __post_init__(self) -> None:
        if self.display not in ('grayscale', 'heatmap', 'color'):
            raise ValueError(
                'pipeline.disparity.display must be grayscale, heatmap or color')
        if self.num_disparities <= 0:
            raise ValueError('disparity.num_disparities must be positive')
        if self.block_size <= 0 or self.block_size % 2 == 0:
            raise ValueError(
                'disparity.block_size must be a positive odd number')
        if not 0 <= self.uniqueness_ratio <= 100:
            raise ValueError('disparity.uniqueness_ratio must be 0..100')
        if self.luma_prefilter not in ('none', 'dog'):
            raise ValueError('disparity.luma_prefilter must be none or dog')
        if self.speckle_window_size < 0 or self.speckle_range < 0:
            raise ValueError('disparity speckle settings must be nonnegative')
        if self.disp12_max_diff < 0:
            raise ValueError('disparity.disp12_max_diff must be nonnegative')


@dataclass(frozen=True)
class UpsampleOptions:
    enabled: bool = False


@dataclass(frozen=True)
class MedianBlurOptions:
    enabled: bool = False
    ksize: int = 7

    def __post_init__(self) -> None:
        if self.ksize <= 0 or self.ksize % 2 == 0:
            raise ValueError(
                'median_blur.ksize must be a positive odd number')


@dataclass(frozen=True)
class MorphCloseOptions:
    enabled: bool = False
    kernel_size: int = 5
    iterations: int = 1

    def __post_init__(self) -> None:
        if self.kernel_size <= 0:
            raise ValueError('morph_close.kernel_size must be positive')
        if self.iterations < 0:
            raise ValueError('morph_close.iterations must be nonnegative')


@dataclass(frozen=True)
class TemporalOptions:
    enabled: bool = False
    method: str = 'ema'
    alpha: float = 0.5
    window: int = 5

    def __post_init__(self) -> None:
        if self.method not in ('ema', 'median'):
            raise ValueError('temporal.method must be ema or median')
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError('temporal.alpha must be in (0, 1]')
        if self.window < 1:
            raise ValueError('temporal.window must be at least 1')


@dataclass(frozen=True)
class DepthOptions:
    window: str = 'depth'
    mode: str = 'image'
    display: str = 'grayscale'
    max_depth: float = 5.0

    def __post_init__(self) -> None:
        if self.mode not in ('image', 'pointcloud'):
            raise ValueError('pipeline.depth.mode must be image or pointcloud')
        if self.display not in ('grayscale', 'heatmap', 'color'):
            raise ValueError(
                'pipeline.depth.display must be grayscale, heatmap or color')
        if self.max_depth <= 0:
            raise ValueError('depth.max_depth must be positive')


@dataclass(frozen=True)
class RoiOptions:
    enabled: bool = False
    top: int = 0
    left: int = 0
    right: int = 0
    bottom: int = 0
    min: tuple[float, float, float] | None = None
    max: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if min(self.top, self.left, self.right, self.bottom) < 0:
            raise ValueError('ROI edge distances must be nonnegative')
        if (self.min is None) != (self.max is None):
            raise ValueError('point-cloud ROI requires both min and max')
        if self.min is not None and self.max is not None:
            if len(self.min) != 3 or len(self.max) != 3:
                raise ValueError('point-cloud ROI bounds must be XYZ triples')
            if any(lo > hi for lo, hi in zip(self.min, self.max)):
                raise ValueError('point-cloud ROI min must not exceed max')

    @property
    def is_pointcloud(self) -> bool:
        return self.min is not None

    def validate_for(self, signal: SignalKind) -> None:
        if signal == SignalKind.POINTCLOUD:
            if self.min is None or self.max is None:
                raise ValueError(
                    'point-cloud ROI requires inclusive XYZ min and max')
        elif self.is_pointcloud:
            raise ValueError(
                'image/disparity/depth ROI uses top/left/right/bottom')


@dataclass(frozen=True)
class CaptureOptions:
    index: int = 0
    width: int = 640
    height: int = 240
    fps: float = 30.0
    fourcc: str = 'YUYV'

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError('capture.index must be nonnegative')
        if self.width <= 0 or self.height <= 0 or self.fps <= 0:
            raise ValueError('capture dimensions and fps must be positive')


StageOptions = (
    CaptureOptions | DenoiseOptions | DownsampleOptions | DisparityOptions |
    UpsampleOptions | MedianBlurOptions | MorphCloseOptions | TemporalOptions |
    DepthOptions | RoiOptions)


@dataclass(frozen=True)
class PipelineStage:
    id: str
    kind: StageKind
    options: StageOptions
    input_signal: SignalKind | None
    output_signal: SignalKind | None


@dataclass(frozen=True)
class PipelinePlan:
    stages: tuple[PipelineStage, ...]

    def of_kind(self, kind: StageKind) -> tuple[PipelineStage, ...]:
        return tuple(stage for stage in self.stages if stage.kind == kind)

    def one(self, kind: StageKind) -> PipelineStage:
        matches = self.of_kind(kind)
        if len(matches) != 1:
            raise ValueError(f'pipeline must contain exactly one {kind.value}')
        return matches[0]

    @property
    def capture(self) -> PipelineStage:
        return self.one(StageKind.CAPTURE)

    @property
    def disparity(self) -> PipelineStage:
        return self.one(StageKind.DISPARITY)

    @property
    def depth(self) -> PipelineStage:
        return self.one(StageKind.DEPTH)

    @property
    def capture_options(self) -> CaptureOptions:
        return cast(CaptureOptions, self.capture.options)

    @property
    def disparity_options(self) -> DisparityOptions:
        return cast(DisparityOptions, self.disparity.options)

    @property
    def depth_options(self) -> DepthOptions:
        return cast(DepthOptions, self.depth.options)

    @property
    def downsample(self) -> PipelineStage | None:
        matches = self.of_kind(StageKind.DOWNSAMPLE)
        return matches[0] if matches else None

    @property
    def upsample(self) -> PipelineStage | None:
        matches = self.of_kind(StageKind.UPSAMPLE)
        return matches[0] if matches else None

    @property
    def rois(self) -> tuple[PipelineStage, ...]:
        return self.of_kind(StageKind.ROI)


@dataclass(frozen=True)
class OpenCvGpuOptions:
    mode: str = 'hh4'
    p1: int = 10
    p2: int = 120

    def __post_init__(self) -> None:
        if self.mode not in ('hh4', 'hh'):
            raise ValueError('opencv_gpu.mode must be hh4 or hh')
        if self.p1 < 0 or self.p2 < 0:
            raise ValueError('opencv_gpu p1/p2 must be nonnegative')


@dataclass(frozen=True)
class S2M2Options:
    checkpoint: str = ''
    device: str = 'cuda:0'
    mixed_precision: bool = True

    def __post_init__(self) -> None:
        kind, separator, index = self.device.strip().lower().partition(':')
        if kind != 'cuda' or (separator and not index.isdigit()):
            raise ValueError(
                'pytorch_s2m2.device must be cuda or cuda:N, '
                f'got {self.device!r}')


@dataclass(frozen=True)
class BackendOptions:
    name: str
    opencv_gpu: OpenCvGpuOptions = field(default_factory=OpenCvGpuOptions)
    pytorch_s2m2: S2M2Options = field(default_factory=S2M2Options)


@dataclass(frozen=True)
class OptionCapability:
    stage: StageKind
    option: str
    minimum: int | None = None
    maximum: int | None = None
    allowed: tuple[int, ...] = ()
    multiple_of: int | None = None
    odd: bool = False

    @property
    def label(self) -> str:
        return f'{self.stage.value}.{self.option}'

    def accepts(self, value: int) -> bool:
        if self.allowed and value not in self.allowed:
            return False
        if self.minimum is not None and value < self.minimum:
            return False
        if self.maximum is not None and value > self.maximum:
            return False
        if self.multiple_of is not None and value % self.multiple_of:
            return False
        if self.odd and value % 2 == 0:
            return False
        return True

    def _rules(self) -> list[str]:
        rules: list[str] = []
        if self.multiple_of is not None:
            rules.append(f'a multiple of {self.multiple_of}')
        if self.allowed:
            values = ', '.join(str(value) for value in self.allowed)
            rules.append(f'one of {values}')
        if self.odd:
            rules.append('odd')
        if self.minimum is not None and self.maximum is not None:
            rules.append(f'between {self.minimum} and {self.maximum}')
        elif self.minimum is not None:
            rules.append(f'at least {self.minimum}')
        elif self.maximum is not None:
            rules.append(f'at most {self.maximum}')
        return rules

    def require(self, value: int) -> None:
        if not self.accepts(value):
            raise ValueError(
                f'{self.label} must be {" and ".join(self._rules())} '
                f'(got {value})')


@dataclass(frozen=True)
class BackendCapabilities:
    compute: bool
    presentation: bool
    stages: frozenset[StageKind]
    capture_layouts: frozenset[str]
    host_export: bool = True
    notes: tuple[str, ...] = ()
    option_ranges: tuple[OptionCapability, ...] = ()
    native_outputs: frozenset[StageKind] = frozenset()
    host_stages: frozenset[StageKind] = frozenset()
    host_export_cost: str = 'copy'
    optional_views: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.native_outputs <= self.stages:
            raise ValueError('native outputs must be supported stages')
        if not self.host_stages <= self.stages:
            raise ValueError('host stages must be supported stages')
        if self.host_export_cost not in ('none', 'copy', 'readback'):
            raise ValueError(
                'host_export_cost must be none, copy or readback')

    def supports(self, kind: StageKind) -> bool:
        return kind in self.stages

    def option_range(
            self, stage: StageKind, option: str) -> OptionCapability | None:
        for capability in self.option_ranges:
            if capability.stage == stage and capability.option == option:
                return capability
        return None

    def require_option(
            self, stage: StageKind, option: str, value: int) -> None:
        capability = self.option_range(stage, option)
        if capability is not None:
            capability.require(value)

    def output_storage(self, stage: StageKind) -> str:
        if stage not in self.stages:
            raise ValueError(f'unsupported stage: {stage.value}')
        return 'device' if stage in self.native_outputs else 'host'

    def supports_optional_view(self, name: str) -> bool:
        return name in self.optional_views


@dataclass(frozen=True)
class InputEvent:
    kind: str
    name: str = ''
    value: float = 0.0


@dataclass
class ViewState:
    yaw: float = 0.0
    pitch: float = 0.0
    distance: float = 1.0


def reject_unknown(
        options: Mapping[str, Any], allowed: set[str], stage: str) -> None:
    unknown = sorted(set(options) - allowed)
    if unknown:
        raise ValueError(
            f'{stage} has unknown option(s): {", ".join(unknown)}')
