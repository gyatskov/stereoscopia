"""Computation backend interfaces.

Backends implement typed operations on neutral frame descriptors.  Pipeline
order, presentation and application policy live on the host; this module must
not import host configuration, camera, application or presenter modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Protocol, runtime_checkable

from ..contracts import (BackendCapabilities, Buffer, CapturedFrame,
                         DenoiseOptions, DisparityFrame, DisparityOptions,
                         HostArray, MedianBlurOptions, MetricDepthFrame,
                         MorphCloseOptions, PipelinePlan, PointCloudFrame,
                         RoiOptions, StereoGeometry, StereoPair, TemporalOptions)


class BackendUnavailable(RuntimeError):
    """Raised when a backend cannot be used in the current environment."""


@runtime_checkable
class ComputeBackend(Protocol):
    name: str
    capabilities: BackendCapabilities

    def __init__(self, plan: PipelinePlan, geometry: StereoGeometry,
                 options: Any) -> None:
        ...

    @classmethod
    def is_available(cls) -> bool:
        ...

    @classmethod
    def unavailable_reason(cls) -> str:
        ...

    def import_capture(self, frame: CapturedFrame) -> StereoPair:
        ...

    def import_pair(self, pair: StereoPair) -> StereoPair:
        ...

    def capture_host_buffer(self, spec: object) -> HostArray | None:
        ...

    def rectify(self, pair: StereoPair) -> StereoPair:
        ...

    def resize_pair(self, pair: StereoPair, width: int,
                    height: int) -> StereoPair:
        ...

    def resize_disparity(self, disparity: DisparityFrame, width: int,
                         height: int) -> DisparityFrame:
        ...

    def resize_buffer(self, buffer: Buffer, width: int,
                      height: int) -> Buffer:
        ...

    def crop(self, buffer: Buffer, top: int, left: int,
             right: int, bottom: int) -> Buffer:
        ...

    def denoise(self, buffer: Buffer, options: DenoiseOptions) -> Buffer:
        ...

    def median_blur(self, buffer: Buffer,
                    options: MedianBlurOptions) -> Buffer:
        ...

    def validity_mask(self, buffer: Buffer) -> Buffer:
        ...

    def morph_close(self, disparity: DisparityFrame,
                    options: MorphCloseOptions) -> DisparityFrame:
        ...

    def temporal(self, stage_id: str, disparity: DisparityFrame,
                 options: TemporalOptions) -> DisparityFrame:
        ...

    def filter_points(self, points: PointCloudFrame,
                      options: RoiOptions) -> PointCloudFrame:
        ...

    def match(self, pair: StereoPair, options: DisparityOptions
              ) -> DisparityFrame:
        ...

    def metric_depth(self, disparity: DisparityFrame,
                     geometry: StereoGeometry) -> MetricDepthFrame:
        ...

    def reproject(self, disparity: DisparityFrame,
                  geometry: StereoGeometry) -> PointCloudFrame:
        ...

    def export_host(self, buffer: Buffer,
                    color_order: str | None = None) -> HostArray:
        ...

    def reset(self) -> None:
        ...

    def synchronize(self) -> None:
        ...

    def close(self) -> None:
        ...


BackendFactory = Callable[[PipelinePlan, StereoGeometry, Any], ComputeBackend]


@dataclass(frozen=True)
class BackendProvider:
    """Registry entry that knows how to lazily construct one backend."""

    name: str
    capabilities: BackendCapabilities
    module: str
    class_name: str
    renderer_module: str | None = None
    renderer_name: str | None = None
    presenter_module: str | None = None
    presenter_name: str | None = None

    def _load(self) -> type[ComputeBackend]:
        import importlib
        module = importlib.import_module(self.module, __package__)
        return getattr(module, self.class_name)

    def backend_class(self) -> type[ComputeBackend]:
        return self._load()

    def is_available(self) -> bool:
        return self.unavailable_reason() == ''

    def unavailable_reason(self) -> str:
        try:
            backend = self._load()
        except (ImportError, OSError) as exc:
            return str(exc)
        reason = getattr(backend, 'unavailable_reason', None)
        if reason is None:
            return ''
        return str(reason())

    def create(self, plan: PipelinePlan, geometry: StereoGeometry,
               options: Any) -> ComputeBackend:
        backend = self._load()
        if not backend.is_available():
            raise BackendUnavailable(backend.unavailable_reason())
        return backend(plan, geometry, options)

    def preflight_options(self, plan: PipelinePlan, options: Any) -> None:
        preflight = getattr(self._load(), 'preflight_options', None)
        if preflight is not None:
            preflight(plan, options)

    def preflight_capture(self, plan: PipelinePlan, width: int,
                          height: int) -> None:
        preflight = getattr(self._load(), 'preflight_capture', None)
        if preflight is not None:
            preflight(plan, width, height)

    def resolve_device(self, options: Any) -> int | None:
        resolver = getattr(self._load(), 'resolve_device', None)
        if resolver is None:
            return None
        device = resolver(options)
        return None if device is None else int(device)

    def preflight_presentation(self, device_index: int | None) -> bool:
        try:
            presenter = self.load_presenter()
        except (ImportError, OSError):
            return False
        if presenter is None:
            return False
        preflight = getattr(presenter, 'preflight_device', None)
        if preflight is None:
            return True
        return bool(preflight(device_index))

    def presentation_unavailable_reason(self) -> str:
        if not self.capabilities.presentation:
            return 'no native presenter; OpenCV fallback is used'
        try:
            presenter = self.load_presenter()
        except (ImportError, OSError) as exc:
            return str(exc)
        if presenter is None:
            return 'no native presenter registered'
        reason = getattr(presenter, 'unavailable_reason', None)
        if reason is None:
            return ''
        return str(reason())

    def presentation_status(self) -> tuple[str, str]:
        reason = self.presentation_unavailable_reason()
        return ('fallback', reason) if reason else ('native', '')

    def load_renderer(self) -> type[Any] | None:
        if self.renderer_module is None or self.renderer_name is None:
            return None
        import importlib
        module = importlib.import_module(self.renderer_module)
        return getattr(module, self.renderer_name)

    def load_presenter(self) -> type[Any] | None:
        if self.presenter_module is None or self.presenter_name is None:
            return None
        import importlib
        module = importlib.import_module(self.presenter_module)
        return getattr(module, self.presenter_name)


class StubBackend:
    """Base class for backends that are not implemented yet."""

    name: ClassVar[str] = 'base'
    reason: ClassVar[str] = 'not implemented'

    @classmethod
    def is_available(cls) -> bool:
        return False

    @classmethod
    def unavailable_reason(cls) -> str:
        return f'stub: {cls.reason}'

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(
            f'The {self.name} backend is not implemented yet')
