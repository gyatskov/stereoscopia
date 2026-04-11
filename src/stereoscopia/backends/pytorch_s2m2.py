"""S2M2 learned stereo matcher on PyTorch CUDA."""

from __future__ import annotations

import importlib
import re
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

from ..contracts import (BackendCapabilities, BufferRole, DisparityFrame,
                         DisparityOptions, PipelinePlan, StereoGeometry,
                         StereoPair)
from .base import BackendUnavailable
from .cuda import CudaBackend

_CHECKPOINT_URL = (
    'https://huggingface.co/minimok/s2m2/resolve/main/CH384NTR3.pth')
_CHECKPOINT_NAME = 'CH384NTR3.pth'
_DEFAULT_CACHE = Path.home() / '.cache' / 'stereoscopia' / 'pytorch_s2m2'


def _requested_device_index(configured: str) -> int | None:
    match = re.fullmatch(r'cuda(?::(\d+))?', configured.strip().lower())
    if match is None:
        raise ValueError(
            f'pytorch_s2m2.device must be cuda or cuda:N, got {configured!r}')
    return None if match.group(1) is None else int(match.group(1))


def _device_index(torch: Any, index: int | None, configured: str) -> int:
    count = int(torch.cuda.device_count())
    if count <= 0:
        raise ValueError('pytorch_s2m2.device requires a CUDA device')
    selected = int(torch.cuda.current_device()) if index is None else index
    if not 0 <= selected < count:
        raise ValueError(
            f'pytorch_s2m2.device {configured!r} is unavailable; '
            f'this host has CUDA devices 0..{count - 1}')
    return selected


def _resolve_device_index(
        torch: Any, index: int | None, configured: str) -> Any:
    return torch.device(
        'cuda', _device_index(torch, index, configured))


def _resolve_device(torch: Any, configured: str) -> Any:
    return _resolve_device_index(
        torch, _requested_device_index(configured), configured)


def _load_runtime() -> tuple[Any, Any]:
    try:
        torch = importlib.import_module('torch')
        model_module = importlib.import_module('s2m2.core.model.s2m2')
    except (ImportError, OSError) as exc:
        raise BackendUnavailable(
            'pytorch_s2m2 requires the optional S2M2 dependencies; install '
            'with uv pip install -e ".[pytorch_s2m2]"') from exc
    if not torch.cuda.is_available():
        raise BackendUnavailable(
            'pytorch_s2m2 requires an available CUDA device')
    return torch, model_module.S2M2


class S2M2Matcher:
    def __init__(self, torch: Any, functional: Any, model: Any,
                 device: Any, mixed_precision: bool):
        self.torch = torch
        self.functional = functional
        self.model = model
        self.device = device
        self.mixed_precision = mixed_precision

    def _pad(self, image: Any) -> tuple[Any, int, int]:
        torch = self.torch
        height, width = image.shape[-2:]
        padded_height = ((height + 31) // 32) * 32
        padded_width = ((width + 31) // 32) * 32
        top = (padded_height - height) // 2
        left = (padded_width - width) // 2
        padded = self.functional.pad(
            image, (left, padded_width - width - left, 0, 0))
        padded = self.functional.pad(
            padded, (0, 0, top, padded_height - height - top))
        pooled = self.functional.adaptive_avg_pool2d(
            padded.float(), (max(height // 32, 1), max(width // 32, 1)))
        padded = self.functional.interpolate(
            pooled, size=(padded_height, padded_width), mode='bilinear',
            align_corners=False)
        padded[:, :, top:top + height, left:left + width] = image
        return padded, top, left

    def match(self, left: Any, right: Any) -> Any:
        torch = self.torch
        if left.shape[1] == 1:
            left = left.expand(-1, 3, -1, -1)
            right = right.expand(-1, 3, -1, -1)
        height, width = left.shape[-2:]
        left_padded, top, left_margin = self._pad(left.flip(dims=(1,)))
        right_padded, _, _ = self._pad(right.flip(dims=(1,)))
        with torch.inference_mode():
            with torch.autocast(
                    device_type='cuda', dtype=torch.float16,
                    enabled=self.mixed_precision):
                predicted = self.model(left_padded, right_padded)[0]
        disparity = predicted[
            :, :, top:top + height, left_margin:left_margin + width]
        return disparity.squeeze(0).squeeze(0).float()


class PytorchS2M2Backend(CudaBackend):
    """S2M2 XL stereo matching using its published pretrained checkpoint."""

    name: ClassVar[str] = 'pytorch_s2m2'
    capabilities: ClassVar[BackendCapabilities] = replace(
        CudaBackend.capabilities, notes=('uses the S2M2 learned matcher',))

    @classmethod
    def unavailable_reason(cls) -> str:
        compute_reason = CudaBackend.unavailable_reason()
        if compute_reason:
            return compute_reason
        try:
            _load_runtime()
        except BackendUnavailable as exc:
            return str(exc)
        return ''

    @classmethod
    def is_available(cls) -> bool:
        return cls.unavailable_reason() == ''

    @classmethod
    def resolve_device(cls, options: Any) -> int:
        configured = options.pytorch_s2m2.device
        torch, _ = _load_runtime()
        return _device_index(
            torch, _requested_device_index(configured), configured)

    @classmethod
    def preflight_options(cls, plan: PipelinePlan, options: Any) -> None:
        configured = options.pytorch_s2m2.checkpoint
        if configured:
            path = Path(configured).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f'S2M2 checkpoint not found: {path}')

    def __init__(self, plan: PipelinePlan, geometry: StereoGeometry,
                 options: Any = None):
        self.preflight_options(plan, options)
        s2m2_options = options.pytorch_s2m2
        configured = s2m2_options.device
        index = _requested_device_index(configured)
        torch, model_class = _load_runtime()
        device = _resolve_device_index(torch, index, configured)
        super().__init__(plan, geometry, options, device=device)
        checkpoint_path = self._checkpoint_path(s2m2_options.checkpoint)
        checkpoint = torch.load(
            checkpoint_path, map_location=self.device, weights_only=True)
        if not isinstance(checkpoint, dict) or 'state_dict' not in checkpoint:
            raise ValueError(
                f'{checkpoint_path} is not an S2M2 checkpoint with '
                'state_dict')
        model = model_class(
            feature_channels=384,
            dim_expansion=1,
            num_transformer=3,
            use_positivity=True,
            output_upsample=False,
            refine_iter=3)
        model.my_load_state_dict(checkpoint['state_dict'])
        self.model = model.to(self.device).eval()
        self.matcher = S2M2Matcher(
            torch, self.functional, self.model, self.device,
            s2m2_options.mixed_precision)

    @staticmethod
    def _checkpoint_path(configured_path: str) -> Path:
        if configured_path:
            path = Path(configured_path).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f'S2M2 checkpoint not found: {path}')
            return path
        if _DEFAULT_CACHE.joinpath(_CHECKPOINT_NAME).is_file():
            return _DEFAULT_CACHE / _CHECKPOINT_NAME
        _DEFAULT_CACHE.mkdir(parents=True, exist_ok=True)
        path = _DEFAULT_CACHE / _CHECKPOINT_NAME
        partial = path.with_suffix('.pth.download')
        try:
            urllib.request.urlretrieve(_CHECKPOINT_URL, partial)
            if partial.stat().st_size < 1_000_000:
                raise RuntimeError('downloaded S2M2 checkpoint is incomplete')
            partial.replace(path)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        return path

    def match(self, pair: StereoPair,
              options: DisparityOptions) -> DisparityFrame:
        left = self._as_device(pair.left.data).float()
        right = self._as_device(pair.right.data).float()
        if left.ndim == 2:
            left = left[:, :, None]
            right = right[:, :, None]
        left = left.permute(2, 0, 1).unsqueeze(0)
        right = right.permute(2, 0, 1).unsqueeze(0)
        disparity = self.matcher.match(left, right)
        valid = self.torch.isfinite(disparity) & (disparity > 0)
        return DisparityFrame(
            self._buffer(disparity, BufferRole.DISPARITY),
            pair.geometry,
            self._buffer(valid, BufferRole.VALIDITY))
