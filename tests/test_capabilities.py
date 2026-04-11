from __future__ import annotations

from dataclasses import replace

import pytest

from stereoscopia.__main__ import main
from stereoscopia.backends import backend_classes, get_backend
from stereoscopia.backends.opencv_cpu import OpenCvCpuBackend
from stereoscopia.config import compile_backend_options, pipeline_plan
from stereoscopia.contracts import OptionCapability, StageKind

from .synthetic import scenario_config


@pytest.mark.parametrize(
    'name', tuple(provider.name for provider in backend_classes()))
def test_registry_capabilities_match_backend_classes(name: str) -> None:
    provider = get_backend(name)
    backend = provider.backend_class()

    assert backend.capabilities == provider.capabilities


def test_capabilities_declare_ranges_storage_views_and_export_costs() -> None:
    cpu = get_backend('opencv_cpu').capabilities
    cpu_disparities = cpu.option_range(
        StageKind.DISPARITY, 'num_disparities')
    assert cpu_disparities is not None
    assert cpu_disparities.multiple_of == 16
    assert cpu.output_storage(StageKind.DISPARITY) == 'host'
    assert cpu.host_stages == cpu.stages
    assert cpu.host_export_cost == 'copy'
    assert not cpu.supports_optional_view('config_tree')

    gpu = get_backend('opencv_gpu').capabilities
    gpu_disparities = gpu.option_range(
        StageKind.DISPARITY, 'num_disparities')
    assert gpu_disparities is not None
    assert gpu_disparities.allowed == (64, 128, 256)
    assert StageKind.DENOISING in gpu.host_stages
    assert StageKind.DISPARITY not in gpu.host_stages

    cuda = get_backend('pytorch_cuda').capabilities
    assert cuda.output_storage(StageKind.DISPARITY) == 'device'
    assert not cuda.host_stages
    assert cuda.host_export_cost == 'readback'
    assert cuda.supports_optional_view('left_window')
    assert not cuda.supports_optional_view('config_tree')

    metal = get_backend('metal').capabilities
    metal_block = metal.option_range(StageKind.DISPARITY, 'block_size')
    assert metal_block is not None
    assert metal_block.maximum == 31
    assert metal.output_storage(StageKind.DEPTH) == 'device'


def test_option_capability_enforces_declared_rules() -> None:
    multiple = OptionCapability(
        StageKind.DISPARITY, 'num_disparities', multiple_of=16)
    multiple.require(64)
    with pytest.raises(ValueError, match='multiple of 16'):
        multiple.require(63)

    window = OptionCapability(
        StageKind.MEDIAN_BLUR, 'ksize', minimum=1, maximum=15, odd=True)
    window.require(15)
    with pytest.raises(ValueError, match='odd and between 1 and 15'):
        window.require(16)
    with pytest.raises(ValueError, match='between 1 and 15'):
        window.require(17)


def test_missing_presenter_is_reported_as_fallback() -> None:
    provider = replace(
        get_backend('pytorch_cuda'),
        presenter_module='stereoscopia.missing_presenter')

    assert provider.preflight_presentation(None) is False
    assert provider.presentation_status()[0] == 'fallback'


def test_backend_preflight_uses_declared_capability_ranges(
        monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = scenario_config('baseline')
    cfg['pipeline'][1]['disparity']['num_disparities'] = 63
    plan = pipeline_plan(cfg)
    options = compile_backend_options(cfg)

    with pytest.raises(ValueError, match='multiple of 16'):
        OpenCvCpuBackend.preflight_options(plan, options)

    permissive = replace(OpenCvCpuBackend.capabilities, option_ranges=())
    monkeypatch.setattr(OpenCvCpuBackend, 'capabilities', permissive)
    OpenCvCpuBackend.preflight_options(plan, options)


def test_cli_reports_compute_and_presentation_separately(
        capsys: pytest.CaptureFixture[str]) -> None:
    assert main(['--list-backends']) == 0
    lines = capsys.readouterr().out.splitlines()

    cpu = next(line for line in lines if line.startswith('opencv_cpu'))
    assert 'compute=available' in cpu
    assert 'presentation=fallback' in cpu

    cuda = next(line for line in lines if line.startswith('pytorch_cuda'))
    assert 'compute=' in cuda
    assert 'presentation=' in cuda
