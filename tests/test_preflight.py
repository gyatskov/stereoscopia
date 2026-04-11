from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import stereoscopia.backends.pytorch_s2m2 as s2m2_module
import stereoscopia.session as session_module
from stereoscopia.backends.metal import MetalBackend
from stereoscopia.backends.opencv_cpu import OpenCvCpuBackend
from stereoscopia.backends.opencv_gpu import OpenCvGpuBackend
from stereoscopia.backends.pytorch_s2m2 import PytorchS2M2Backend
from stereoscopia.config import compile_backend_options, pipeline_plan
from stereoscopia.pipeline import disparity_input_size
from stereoscopia.session import StereoSession

from .synthetic import scenario_config


def plan_and_options(cfg: dict[str, Any]) -> tuple[Any, Any]:
    return pipeline_plan(cfg), compile_backend_options(cfg)


def update_stage(cfg: dict[str, Any], name: str,
                 values: dict[str, Any]) -> None:
    for entry in cfg['pipeline']:
        if name in entry:
            entry[name].update(values)
            return
    raise AssertionError(f'missing pipeline stage: {name}')


def test_opencv_cpu_rejects_unaligned_disparities() -> None:
    cfg = scenario_config('baseline')
    update_stage(cfg, 'disparity', {'num_disparities': 63})
    plan, options = plan_and_options(cfg)

    with pytest.raises(ValueError, match='multiple of 16'):
        OpenCvCpuBackend.preflight_options(plan, options)


def test_opencv_gpu_rejects_unsupported_disparities() -> None:
    cfg = scenario_config('baseline')
    update_stage(cfg, 'disparity', {'num_disparities': 80})
    plan, options = plan_and_options(cfg)

    with pytest.raises(ValueError, match='one of 64, 128, 256'):
        OpenCvGpuBackend.preflight_options(plan, options)


@pytest.mark.parametrize('stage, values, message', [
    ('disparity', {'block_size': 33}, 'block_size'),
    ('denoising', {'template_window_size': 17}, 'template_window_size'),
    ('median_blur', {'ksize': 17}, 'median_blur.ksize'),
    ('morph_close', {'kernel_size': 4}, 'morph_close.kernel_size'),
])
def test_metal_rejects_out_of_range_filter_options(
        stage: str, values: dict[str, Any], message: str) -> None:
    cfg = scenario_config('effects')
    update_stage(cfg, stage, values)
    plan, options = plan_and_options(cfg)

    with pytest.raises(ValueError, match=message):
        MetalBackend.preflight_options(plan, options)


def test_metal_rejects_an_oversized_temporal_median_window() -> None:
    cfg = scenario_config('baseline')
    cfg['pipeline'].insert(2, {
        'temporal': {'enabled': True, 'method': 'median', 'window': 17}})
    plan, options = plan_and_options(cfg)

    with pytest.raises(ValueError, match='at most 15'):
        MetalBackend.preflight_options(plan, options)


def test_s2m2_rejects_a_missing_configured_checkpoint(
        tmp_path: Path) -> None:
    cfg = scenario_config('baseline')
    cfg['backend'] = {
        'name': 'pytorch_s2m2',
        'pytorch_s2m2': {'checkpoint': str(tmp_path / 'missing.pth')},
    }
    plan, options = plan_and_options(cfg)

    with pytest.raises(FileNotFoundError, match='checkpoint not found'):
        PytorchS2M2Backend.preflight_options(plan, options)


def test_s2m2_configured_checkpoint_is_used_without_downloading(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = tmp_path / 'CH384NTR3.pth'
    checkpoint.write_bytes(b'local checkpoint')

    def fail_download(*args: Any, **kwargs: Any) -> None:
        pytest.fail('configured S2M2 checkpoint must not be downloaded again')

    monkeypatch.setattr(
        s2m2_module.urllib.request, 'urlretrieve', fail_download)

    assert PytorchS2M2Backend._checkpoint_path(str(checkpoint)) == checkpoint


def test_opencv_cpu_checks_the_disparity_stage_width() -> None:
    plan, _ = plan_and_options(scenario_config('baseline'))

    with pytest.raises(ValueError, match='disparity-stage image width'):
        OpenCvCpuBackend.preflight_capture(plan, 64, 240)
    OpenCvCpuBackend.preflight_capture(plan, 68, 240)


def test_disparity_input_size_accounts_for_downsample_and_image_roi() -> None:
    cfg = scenario_config('baseline')
    cfg['pipeline'].insert(1, {'downsample': {'enabled': True, 'scale': 0.5}})
    cfg['pipeline'].insert(2, {
        'roi': {'enabled': True, 'top': 2, 'bottom': 3,
                'left': 4, 'right': 5}})
    plan = pipeline_plan(cfg)

    assert disparity_input_size(plan, 320, 240) == (151, 115)


def test_session_rejects_static_backend_options_before_camera(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    cfg = scenario_config('baseline')
    update_stage(cfg, 'disparity', {'num_disparities': 63})
    monkeypatch.setattr(
        session_module, 'open_camera',
        lambda capture_cfg: events.append('camera-open'))

    with pytest.raises(ValueError, match='multiple of 16'):
        StereoSession(cfg, 'opencv_cpu')

    assert events == []


def test_session_preflights_options_before_device_allocation(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    def preflight_options(plan: Any, options: Any) -> None:
        events.append('options')
        raise ValueError('bad static options')

    provider = SimpleNamespace(
        name='fake',
        is_available=lambda: True,
        unavailable_reason=lambda: '',
        capabilities=SimpleNamespace(presentation=True),
        preflight_options=preflight_options,
        resolve_device=lambda options: events.append('device'),
        preflight_presentation=lambda index: events.append('presentation'),
    )
    monkeypatch.setattr(
        session_module, 'get_backend', lambda name: provider)
    monkeypatch.setattr(
        session_module, 'open_camera',
        lambda capture_cfg: events.append('camera-open'))

    with pytest.raises(ValueError, match='bad static options'):
        StereoSession(scenario_config('baseline'), 'fake')

    assert events == ['options']


def test_session_checks_capture_shape_before_backend_creation(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    class FakeCamera:
        def release(self) -> None:
            events.append('camera-release')

    def open_camera(capture_cfg: Any) -> tuple[Any, int, int, float]:
        events.append('camera-open')
        return FakeCamera(), 128, 48, 30.0

    monkeypatch.setattr(session_module, 'open_camera', open_camera)
    monkeypatch.setattr(
        session_module, 'create_backend',
        lambda *args: events.append('backend-create'))

    with pytest.raises(ValueError, match='disparity-stage image width'):
        StereoSession(scenario_config('baseline'), 'opencv_cpu')

    assert events == ['camera-open', 'camera-release']


def test_accelerator_helper_propagates_required_initialization_failures(
        monkeypatch: pytest.MonkeyPatch) -> None:
    from . import test_accelerator_backends as accelerator

    provider = SimpleNamespace(
        is_available=lambda: True, unavailable_reason=lambda: '')

    def fail_create(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError('required backend initialization failed')

    monkeypatch.setattr(accelerator, 'get_backend', lambda name: provider)
    monkeypatch.setattr(accelerator, 'create_backend', fail_create)
    cfg = accelerator.accelerator_config('pytorch_cuda')

    with pytest.raises(RuntimeError, match='initialization failed'):
        accelerator.create_accelerator('pytorch_cuda', cfg)
