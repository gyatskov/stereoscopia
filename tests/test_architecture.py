from __future__ import annotations

import ast
import importlib
import sys
from collections.abc import Collection
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import stereoscopia.session as session_module
from stereoscopia.__main__ import main
from stereoscopia.backends import (backend_classes, create_backend,
                                    get_backend)
from stereoscopia.backends.cuda import CudaBackend
from stereoscopia.backends.opencv_cpu import OpenCvCpuBackend
from stereoscopia.backends.presentation.opencv import OpenCvFrameRenderer
from stereoscopia.calibration import build_geometry
from stereoscopia.config import compile_backend_options, pipeline_plan
from stereoscopia.contracts import (Buffer, BufferLayout, BufferRole,
                                    CaptureOptions, DepthOptions,
                                    DisparityFrame, DisparityOptions,
                                    FrameGeometry, LayoutKind,
                                    MetricDepthFrame, PipelinePlan,
                                    PipelineStage, StageKind)

from .synthetic import (CAPTURE_WIDTH, FRAME_HEIGHT, IDEAL_CALIBRATION,
                        VIEWER_CONFIG, scenario_config)

BACKEND_ROOT = Path(__file__).resolve().parents[1] / 'src' / 'stereoscopia' / (
    'backends')
HOST_MODULES = {
    'stereoscopia.app',
    'stereoscopia.session',
    'stereoscopia.config',
    'stereoscopia.pipeline',
    'stereoscopia.camera',
    'stereoscopia.output',
    'stereoscopia.config_watch',
    'stereoscopia.view_controller',
    'stereoscopia.visualization',
}
CONCRETE_BACKEND_MODULES = frozenset(
    provider.module for provider in backend_classes())
CONCRETE_BACKEND_CLASSES = frozenset(
    provider.class_name for provider in backend_classes())
CONCRETE_BACKEND_NAMES = frozenset(
    provider.name for provider in backend_classes())
GUI_MODULES = ('glfw', 'OpenGL', 'Cocoa', 'MetalKit')


def module_imports(tree: ast.AST, package: tuple[str, ...]) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[:len(package) - node.level + 1]
                parts = (*base, *(node.module or '').split('.'))
                modules.add('.'.join(part for part in parts if part))
            elif node.module:
                modules.add(node.module)
    return modules


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding='utf-8'))
    relative = path.relative_to(BACKEND_ROOT.parent).with_suffix('')
    package = ('stereoscopia', *relative.parts[:-1])
    return module_imports(tree, package)


def dynamic_import_modules(tree: ast.AST) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        func = node.func
        is_import_module = (
            isinstance(func, ast.Attribute) and func.attr == 'import_module')
        is_dunder_import = (
            isinstance(func, ast.Name) and func.id == '__import__')
        if not (is_import_module or is_dunder_import):
            continue
        target = node.args[0]
        if isinstance(target, ast.Constant) and isinstance(target.value, str):
            modules.add(target.value)
    return modules


def boundary_violations(modules: set[str],
                        forbidden: Collection[str]) -> list[str]:
    return sorted(
        module for module in modules
        if any(module == banned or module.startswith(f'{banned}.')
               for banned in forbidden))


def backend_name_comparisons(tree: ast.AST) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        for expression in (node.left, *node.comparators):
            for literal in ast.walk(expression):
                if (isinstance(literal, ast.Constant) and
                        literal.value in CONCRETE_BACKEND_NAMES):
                    found.add(str(literal.value))
    return found


def concrete_backend_references(tree: ast.AST) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Name) and
                node.id in CONCRETE_BACKEND_CLASSES):
            found.add(node.id)
        elif (isinstance(node, ast.Attribute) and
                node.attr in CONCRETE_BACKEND_CLASSES):
            found.add(node.attr)
    return found


def compute_backend_paths() -> list[Path]:
    paths: list[Path] = []
    for path in BACKEND_ROOT.rglob('*.py'):
        if 'presentation' in path.relative_to(BACKEND_ROOT).parts:
            continue
        paths.append(path)
    return paths


def test_backends_do_not_import_host_orchestration() -> None:
    for path in BACKEND_ROOT.rglob('*.py'):
        modules = imported_modules(path)
        violations = boundary_violations(modules, HOST_MODULES)
        assert not violations, f'{path}: imports {violations}'


def test_compute_backends_do_not_import_presentation() -> None:
    for path in compute_backend_paths():
        violations = boundary_violations(
            imported_modules(path), {'stereoscopia.backends.presentation'})
        assert not violations, f'{path}: imports {violations}'


def test_compute_constant_dynamic_imports_stay_inside_the_boundary() -> None:
    forbidden = HOST_MODULES | {'stereoscopia.backends.presentation'}
    for path in compute_backend_paths():
        tree = ast.parse(path.read_text(encoding='utf-8'))
        violations = boundary_violations(
            dynamic_import_modules(tree), forbidden)
        assert not violations, f'{path}: dynamically imports {violations}'


def test_host_orchestration_has_no_concrete_backend_knowledge() -> None:
    for module_name in ('app', 'session'):
        path = BACKEND_ROOT.parent / f'{module_name}.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        concrete_imports = module_imports(tree, ('stereoscopia',)) & (
            CONCRETE_BACKEND_MODULES)
        assert not concrete_imports, (
            f'{path}: imports concrete backends {sorted(concrete_imports)}')
        dynamic_imports = dynamic_import_modules(tree)
        concrete_dynamic = boundary_violations(
            dynamic_imports, CONCRETE_BACKEND_MODULES)
        assert not concrete_dynamic, (
            f'{path}: dynamically imports concrete backends '
            f'{concrete_dynamic}')
        references = concrete_backend_references(tree)
        assert not references, f'{path}: references {sorted(references)}'
        comparisons = backend_name_comparisons(tree)
        assert not comparisons, (
            f'{path}: compares backend names {sorted(comparisons)}')


def test_architecture_scanners_detect_deliberate_violations() -> None:
    tree = ast.parse(
        "import importlib\n"
        "from stereoscopia.backends.cuda import CudaBackend\n"
        "backend = CudaBackend(plan, geometry, options)\n"
        "importlib.import_module('stereoscopia.session')\n"
        "if backend_name == 'metal':\n"
        "    pass\n")
    assert 'stereoscopia.backends.cuda' in module_imports(
        tree, ('stereoscopia',))
    assert dynamic_import_modules(tree) == {'stereoscopia.session'}
    assert concrete_backend_references(tree) == {'CudaBackend'}
    assert backend_name_comparisons(tree) == {'metal'}


def test_compute_backends_expose_the_typed_protocol() -> None:
    for backend_type in (OpenCvCpuBackend, CudaBackend):
        for name in (
                'import_capture', 'import_pair', 'rectify', 'resize_pair',
                'resize_disparity', 'resize_buffer', 'crop', 'denoise',
                'median_blur', 'validity_mask', 'morph_close', 'temporal',
                'match', 'filter_points', 'metric_depth', 'reproject',
                'export_host', 'reset', 'close'):
            assert callable(getattr(backend_type, name)), (
                f'{backend_type.__name__}.{name} is missing')


def test_pipeline_plan_is_immutable() -> None:
    options = DisparityOptions()
    stage = PipelineStage(
        'disparity:0', StageKind.DISPARITY, options, None, None)
    plan = PipelinePlan((stage,))
    try:
        setattr(plan, 'stages', ())
    except (FrozenInstanceError, AttributeError, TypeError):
        pass
    else:
        raise AssertionError('PipelinePlan must be immutable')
    assert plan.stages == (stage,)
    assert plan.disparity is stage


def test_pipeline_plan_exposes_typed_stage_options() -> None:
    plan = pipeline_plan(scenario_config('baseline'))
    assert isinstance(plan.capture_options, CaptureOptions)
    assert isinstance(plan.disparity_options, DisparityOptions)
    assert isinstance(plan.depth_options, DepthOptions)


def test_depth_display_accepts_color() -> None:
    assert DepthOptions(display='color').display == 'color'
    with pytest.raises(ValueError, match='grayscale, heatmap or color'):
        DepthOptions(display='rainbow')


def test_disparity_display_accepts_color() -> None:
    assert DisparityOptions(display='color').display == 'color'
    with pytest.raises(ValueError, match='grayscale, heatmap or color'):
        DisparityOptions(display='rainbow')


def test_unavailable_backends_explain_themselves() -> None:
    for name in ('metal', 'opencv_gpu'):
        provider = get_backend(name)
        if provider.is_available():
            continue
        reason = provider.unavailable_reason()
        assert reason
        assert ('metal' in reason.lower() or
                'cuda' in reason.lower() or
                'opencv' in reason.lower())


@pytest.mark.hardware
def test_capture_buffers_stay_native_until_export() -> None:
    reason = CudaBackend.unavailable_reason()
    if reason:
        pytest.skip(reason)
    import torch

    geometry = build_geometry(
        IDEAL_CALIBRATION, CAPTURE_WIDTH, FRAME_HEIGHT)
    backend = CudaBackend(PipelinePlan(()), geometry)
    try:
        tensor = torch.zeros((2, 2), device='cuda', dtype=torch.float32)
        buffer = Buffer(tensor, BufferLayout(
            shape=(2, 2), dtype='float32', layout=LayoutKind.HW,
            channels=1, channel_order='gray', role=BufferRole.DISPARITY,
            device='cuda'))
        exported = backend.export_host(buffer)
        assert exported.shape == (2, 2)
        assert exported.dtype == np.float32
    finally:
        backend.close()


@pytest.mark.parametrize(
    'backend_name', (
        'opencv_cpu',
        pytest.param('pytorch_cuda', marks=pytest.mark.hardware),
        pytest.param('metal', marks=pytest.mark.hardware),
    ))
def test_compute_construction_works_with_gui_imports_unavailable(
        monkeypatch: pytest.MonkeyPatch, backend_name: str) -> None:
    provider = get_backend(backend_name)
    if not provider.is_available():
        pytest.skip(provider.unavailable_reason())
    for module in GUI_MODULES:
        monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(ImportError):
        importlib.import_module('glfw')
    monkeypatch.delitem(sys.modules, provider.module, raising=False)
    cfg = scenario_config('baseline')
    backend = create_backend(
        backend_name, pipeline_plan(cfg),
        build_geometry(IDEAL_CALIBRATION, CAPTURE_WIDTH, FRAME_HEIGHT),
        compile_backend_options(cfg, backend_name))
    try:
        assert backend.name == backend_name
    finally:
        backend.close()


def test_generic_renderer_reads_descriptors_and_exports_only() -> None:
    class OpaquePayload:
        def __getattr__(self, name: str) -> Any:
            raise AssertionError(
                f'generic consumer accessed native payload.{name}')

        def __array__(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError('generic consumer converted native payload')

    calls: list[tuple[Buffer, str | None]] = []

    class ExportOnlyBackend:
        def export_host(self, buffer: Buffer,
                        color_order: str | None = None) -> np.ndarray:
            calls.append((buffer, color_order))
            return np.zeros((2, 3), dtype=np.float32)

    layout = BufferLayout(
        shape=(2, 3), dtype='float32', layout=LayoutKind.HW, channels=1,
        channel_order='gray', role=BufferRole.DISPARITY, device='gpu')
    buffer = Buffer(OpaquePayload(), layout)
    geometry = FrameGeometry.identity(3, 2)
    renderer = OpenCvFrameRenderer(ExportOnlyBackend(), VIEWER_CONFIG)
    assert buffer.extent == (3, 2)
    image = renderer.render_image(buffer, 'rgb')
    disparity = renderer.render_disparity(
        DisparityFrame(buffer, geometry), 'grayscale')
    depth = renderer.render_depth(
        MetricDepthFrame(buffer, geometry), DepthOptions())
    assert image.shape == (2, 3)
    assert disparity.shape == (2, 3)
    assert depth.shape == (2, 3)
    assert calls == [(buffer, 'bgr'), (buffer, None), (buffer, None)]


def test_cli_help_exits_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(['--help'])
    assert exc.value.code == 0
    assert 'usage' in capsys.readouterr().out.lower()


def test_cli_lists_backends(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(['--list-backends']) == 0
    assert 'opencv_cpu' in capsys.readouterr().out


def test_session_cleanup_uses_reverse_order(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    class FakeCamera:
        def release(self) -> None:
            events.append('camera-release')

    class FakeBackend:
        name = 'fake'

        def synchronize(self) -> None:
            events.append('synchronize')

        def close(self) -> None:
            events.append('backend-close')

    class FakeRenderer:
        def __init__(self, backend: object, viewer_cfg: object) -> None:
            events.append('renderer-init')

        def close(self) -> None:
            events.append('renderer-close')

    class FakePresenter:
        supports_config_tree = False

        def __init__(self, backend: object, viewer_cfg: object) -> None:
            events.append('presenter-init')

        def close(self) -> None:
            events.append('presenter-close')

    provider = SimpleNamespace(
        name='fake',
        is_available=lambda: True,
        unavailable_reason=lambda: '',
        capabilities=SimpleNamespace(presentation=False),
        load_renderer=lambda: None,
        load_presenter=lambda: None,
    )
    backend = FakeBackend()
    cam = FakeCamera()
    cfg = scenario_config('baseline')
    cfg['video'] = {'output': None}
    cfg['config_tree'] = {'enabled': False}

    monkeypatch.setattr(session_module, 'get_backend', lambda name: provider)
    monkeypatch.setattr(
        session_module, 'create_backend', lambda *args: backend)
    monkeypatch.setattr(
        session_module, 'open_camera',
        lambda capture_cfg: (cam, 640, 240, 30.0))
    monkeypatch.setattr(
        session_module, 'OpenCvFrameRenderer', FakeRenderer)
    monkeypatch.setattr(
        session_module, 'OpenCvPresenter', FakePresenter)

    session = session_module.StereoSession(cfg, 'fake')
    session.close()
    assert events == [
        'renderer-init', 'presenter-init', 'synchronize', 'presenter-close',
        'renderer-close', 'backend-close', 'camera-release']


def test_session_closes_camera_when_initialization_fails(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    class FakeCamera:
        def release(self) -> None:
            events.append('camera-release')

    provider = SimpleNamespace(
        name='fake',
        is_available=lambda: True,
        unavailable_reason=lambda: '',
        capabilities=SimpleNamespace(presentation=False),
        load_renderer=lambda: None,
        load_presenter=lambda: None,
    )
    cam = FakeCamera()
    cfg = scenario_config('baseline')

    def fail(*_args: object) -> None:
        raise RuntimeError('boom')

    monkeypatch.setattr(session_module, 'get_backend', lambda name: provider)
    monkeypatch.setattr(
        session_module, 'open_camera',
        lambda capture_cfg: (cam, 640, 240, 30.0))
    monkeypatch.setattr(session_module, 'create_backend', fail)

    with pytest.raises(RuntimeError, match='boom'):
        session_module.StereoSession(cfg, 'fake')
    assert events == ['camera-release']
