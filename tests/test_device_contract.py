from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

import stereoscopia.backends.pytorch_s2m2 as s2m2_module
import stereoscopia.session as session_module
from stereoscopia.backends import get_backend
from stereoscopia.backends.cuda import CudaBackend
from stereoscopia.backends.presentation.base import PresentationDeviceMismatch
from stereoscopia.backends.pytorch_s2m2 import (PytorchS2M2Backend,
                                                _requested_device_index,
                                                _resolve_device)
from stereoscopia.contracts import (BackendOptions, Buffer, BufferRole,
                                    DisparityOptions, FrameGeometry,
                                    PipelinePlan, S2M2Options, StereoPair)

from .synthetic import scenario_config


class FakeCuda:
    def __init__(self, count: int, current: int) -> None:
        self.count = count
        self.current = current

    def device_count(self) -> int:
        return self.count

    def current_device(self) -> int:
        return self.current


class FakeTorch:
    def __init__(self, count: int, current: int = 0) -> None:
        self.cuda = FakeCuda(count, current)

    def device(self, kind: str, index: int) -> tuple[str, int]:
        return kind, index


def test_requested_device_index_parses_explicit_cuda_devices() -> None:
    assert _requested_device_index('cuda:0') == 0
    assert _requested_device_index('cuda:3') == 3
    assert _requested_device_index('cuda') is None
    for invalid in ('cpu', 'cuda:', 'cuda:x', 'cuda:-1', '0'):
        with pytest.raises(ValueError, match='cuda'):
            _requested_device_index(invalid)


def test_resolve_device_honors_and_validates_the_index() -> None:
    torch = FakeTorch(count=2, current=1)

    assert _resolve_device(torch, 'cuda:0') == ('cuda', 0)
    assert _resolve_device(torch, 'cuda:1') == ('cuda', 1)
    assert _resolve_device(torch, 'cuda') == ('cuda', 1)
    with pytest.raises(ValueError, match='cuda:2'):
        _resolve_device(torch, 'cuda:2')


def test_s2m2_resolve_device_returns_the_configured_index(
        monkeypatch: pytest.MonkeyPatch) -> None:
    torch = FakeTorch(count=2, current=1)
    monkeypatch.setattr(
        s2m2_module, '_load_runtime', lambda: (torch, object))
    options = BackendOptions(
        'pytorch_s2m2', pytorch_s2m2=S2M2Options(device='cuda:1'))

    assert PytorchS2M2Backend.resolve_device(options) == 1
    assert PytorchS2M2Backend.resolve_device(BackendOptions(
        'pytorch_s2m2', pytorch_s2m2=S2M2Options(device='cuda'))) == 1
    with pytest.raises(ValueError, match='cuda:2'):
        PytorchS2M2Backend.resolve_device(BackendOptions(
            'pytorch_s2m2', pytorch_s2m2=S2M2Options(device='cuda:2')))


def test_s2m2_passes_the_selected_device_to_the_cuda_base(
        monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []
    torch = FakeTorch(count=2, current=1)
    monkeypatch.setattr(
        s2m2_module, '_load_runtime', lambda: (torch, object))

    def stop_after_device(self: Any, plan: Any, geometry: Any,
                          options: Any, device: Any = None) -> None:
        calls.append(device)
        raise RuntimeError('stop before checkpoint')

    monkeypatch.setattr(CudaBackend, '__init__', stop_after_device)
    options = BackendOptions(
        'pytorch_s2m2', pytorch_s2m2=S2M2Options(device='cuda:1'))

    with pytest.raises(RuntimeError, match='stop before checkpoint'):
        PytorchS2M2Backend(
            PipelinePlan(()), cast(Any, object()), options)

    assert calls == [('cuda', 1)]


def test_s2m2_uses_model_inference_and_never_the_inherited_sad(
        monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip('torch')
    sad_calls: list[Any] = []

    def sad_match(*args: Any, **kwargs: Any) -> Any:
        sad_calls.append((args, kwargs))
        return None

    class SpyMatcher:
        def __init__(self) -> None:
            self.shapes: list[tuple[int, ...]] = []

        def match(self, left: Any, right: Any) -> Any:
            self.shapes.append(tuple(left.shape))
            return torch.zeros(
                (int(left.shape[-2]), int(left.shape[-1])),
                dtype=left.dtype)

    monkeypatch.setattr(CudaBackend, 'match', sad_match)
    backend = cast(Any, object.__new__(PytorchS2M2Backend))
    backend.torch = torch
    backend.matcher = SpyMatcher()
    backend._as_device = lambda value: torch.as_tensor(np.asarray(value))
    backend._buffer = lambda tensor, role, channel_order='gray': (
        Buffer.host(tensor.detach().cpu().numpy(), role, channel_order))
    height, width = 4, 5
    pair = StereoPair(
        Buffer.host(np.zeros((height, width), dtype=np.uint8),
                    BufferRole.RAW_EYE),
        Buffer.host(np.zeros((height, width), dtype=np.uint8),
                    BufferRole.RAW_EYE),
        FrameGeometry.identity(width, height))

    result = backend.match(pair, DisparityOptions())

    assert sad_calls == []
    assert len(backend.matcher.shapes) == 1
    assert backend.matcher.shapes[0][:2] == (1, 1)
    assert result.data.extent == (width, height)
    assert result.validity is not None


def test_cuda_base_resolves_the_default_device() -> None:
    assert CudaBackend.resolve_device(BackendOptions('pytorch_cuda')) == 0
    assert get_backend(
        'pytorch_cuda').resolve_device(BackendOptions('pytorch_cuda')) == 0


def test_session_preflights_the_presentation_device_before_camera(
        monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[Any] = []

    def preflight(index: int | None) -> bool:
        events.append(('preflight', index))
        raise PresentationDeviceMismatch('mismatched device')

    provider = SimpleNamespace(
        name='fake',
        is_available=lambda: True,
        unavailable_reason=lambda: '',
        capabilities=SimpleNamespace(presentation=True),
        resolve_device=lambda _options: 1,
        preflight_presentation=preflight,
    )
    monkeypatch.setattr(
        session_module, 'get_backend', lambda name: provider)
    monkeypatch.setattr(
        session_module, 'open_camera',
        lambda capture_cfg: events.append('camera-open'))

    with pytest.raises(PresentationDeviceMismatch, match='mismatched'):
        session_module.StereoSession(scenario_config('baseline'), 'fake')

    assert events == [('preflight', 1)]


def test_s2m2_rejects_an_invalid_device_before_base_initialization(
        monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    torch = FakeTorch(count=1)

    monkeypatch.setattr(
        s2m2_module, '_load_runtime', lambda: (torch, object))
    monkeypatch.setattr(
        CudaBackend, '__init__',
        lambda *_args, **_kwargs: calls.append('base'))
    options = BackendOptions(
        'pytorch_s2m2', pytorch_s2m2=S2M2Options(device='cuda:4'))

    with pytest.raises(ValueError, match='cuda:4'):
        PytorchS2M2Backend(
            PipelinePlan(()), cast(Any, object()), options)

    assert calls == []
