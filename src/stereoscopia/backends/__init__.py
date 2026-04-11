"""Backend composition boundary and capability registry."""

from __future__ import annotations

from typing import Any

from ..contracts import (BackendCapabilities, OptionCapability, PipelinePlan,
                         StageKind, StereoGeometry)
from .base import BackendProvider, BackendUnavailable, ComputeBackend

_ALL_STAGES = frozenset(StageKind)
_CAPTURE_LAYOUTS = frozenset({'yuyv', 'mono', 'bgr'})
_NATIVE_VIEWS = frozenset({'left_window', 'right_window'})
_GPU_HOST_STAGES = _ALL_STAGES - {StageKind.DISPARITY}
_METAL_OPTIONS = (
    OptionCapability(StageKind.DISPARITY, 'block_size', maximum=31),
    OptionCapability(
        StageKind.DENOISING, 'template_window_size',
        minimum=1, maximum=15, odd=True),
    OptionCapability(
        StageKind.MEDIAN_BLUR, 'ksize', minimum=1, maximum=15, odd=True),
    OptionCapability(
        StageKind.MORPH_CLOSE, 'kernel_size',
        minimum=1, maximum=15, odd=True),
    OptionCapability(StageKind.TEMPORAL, 'window', maximum=15),
)

_PROVIDERS: dict[str, BackendProvider] = {
    provider.name: provider for provider in (
        BackendProvider(
            'opencv_cpu',
            BackendCapabilities(
                compute=True, presentation=False, stages=_ALL_STAGES,
                capture_layouts=_CAPTURE_LAYOUTS,
                host_stages=_ALL_STAGES, host_export_cost='copy',
                option_ranges=(
                    OptionCapability(
                        StageKind.DISPARITY, 'num_disparities',
                        multiple_of=16),)),
            'stereoscopia.backends.opencv_cpu', 'OpenCvCpuBackend'),
        BackendProvider(
            'opencv_gpu',
            BackendCapabilities(
                compute=True, presentation=False, stages=_ALL_STAGES,
                capture_layouts=_CAPTURE_LAYOUTS,
                notes=('image effects run partly on the host',),
                host_stages=_GPU_HOST_STAGES,
                option_ranges=(
                    OptionCapability(
                        StageKind.DISPARITY, 'num_disparities',
                        allowed=(64, 128, 256)),)),
            'stereoscopia.backends.opencv_gpu', 'OpenCvGpuBackend'),
        BackendProvider(
            'opencl',
            BackendCapabilities(
                compute=False, presentation=False, stages=frozenset(),
                capture_layouts=frozenset(),
                notes=('native OpenCL backend not implemented',)),
            'stereoscopia.backends.opencl', 'OpenClBackend'),
        BackendProvider(
            'metal',
            BackendCapabilities(
                compute=True, presentation=True, stages=_ALL_STAGES,
                capture_layouts=_CAPTURE_LAYOUTS,
                notes=('native Metal preview keeps processed frames on '
                       'device',),
                option_ranges=_METAL_OPTIONS,
                native_outputs=_ALL_STAGES, host_export_cost='readback',
                optional_views=_NATIVE_VIEWS),
            'stereoscopia.backends.metal', 'MetalBackend',
            renderer_module='stereoscopia.backends.presentation.metal',
            renderer_name='MetalFrameRenderer',
            presenter_module='stereoscopia.backends.presentation.metal',
            presenter_name='MetalPresenter'),
        BackendProvider(
            'pytorch_cuda',
            BackendCapabilities(
                compute=True, presentation=True, stages=_ALL_STAGES,
                capture_layouts=_CAPTURE_LAYOUTS,
                notes=('native CUDA/OpenGL preview stays on device',),
                native_outputs=_ALL_STAGES, host_export_cost='readback',
                optional_views=_NATIVE_VIEWS),
            'stereoscopia.backends.cuda', 'CudaBackend',
            renderer_module='stereoscopia.backends.presentation.cuda',
            renderer_name='CudaFrameRenderer',
            presenter_module='stereoscopia.backends.presentation.cuda',
            presenter_name='CudaPresenter'),
        BackendProvider(
            'pytorch_s2m2',
            BackendCapabilities(
                compute=True, presentation=True, stages=_ALL_STAGES,
                capture_layouts=_CAPTURE_LAYOUTS,
                notes=('uses the S2M2 learned matcher',),
                native_outputs=_ALL_STAGES, host_export_cost='readback',
                optional_views=_NATIVE_VIEWS),
            'stereoscopia.backends.pytorch_s2m2', 'PytorchS2M2Backend',
            renderer_module='stereoscopia.backends.presentation.cuda',
            renderer_name='CudaFrameRenderer',
            presenter_module='stereoscopia.backends.presentation.cuda',
            presenter_name='CudaPresenter'),
    )
}

__all__ = [
    'BackendProvider',
    'BackendUnavailable',
    'ComputeBackend',
    'backend_classes',
    'create_backend',
    'get_backend',
]


def backend_classes() -> tuple[BackendProvider, ...]:
    return tuple(_PROVIDERS.values())


def get_backend(name: str) -> BackendProvider:
    try:
        return _PROVIDERS[name]
    except KeyError:
        choices = ', '.join(_PROVIDERS)
        raise BackendUnavailable(
            f'unknown backend {name!r}; choose one of: {choices}') from None


def create_backend(name: str, plan: PipelinePlan, geometry: StereoGeometry,
                   options: Any) -> ComputeBackend:
    provider = get_backend(name)
    if not provider.is_available():
        raise BackendUnavailable(
            f'{name} backend unavailable: {provider.unavailable_reason()}')
    return provider.create(plan, geometry, options)
