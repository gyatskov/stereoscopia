"""Torch implementations of shared filter primitives."""

from __future__ import annotations

from typing import Any


class TorchDenoiser:
    def __init__(self, cfg: dict[str, Any], torch: Any,
                 functional: Any):
        self.cfg = cfg
        self.torch = torch
        self.functional = functional

    @property
    def enabled(self) -> bool:
        return bool(self.cfg['enabled'])

    def apply(self, image: Any) -> Any:
        if not self.enabled:
            return image
        kernel_size = int(self.cfg['template_window_size'])
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(
                'pipeline.denoising.template_window_size must be a positive '
                'odd number')
        batch, channels, height, width = image.shape
        radius = kernel_size // 2
        padded = self.functional.pad(
            image, (radius, radius, radius, radius), mode='replicate')
        patches = self.functional.unfold(padded, kernel_size=kernel_size)
        patches = patches.view(
            batch, channels, kernel_size * kernel_size, height * width)
        center = image.flatten(start_dim=2).unsqueeze(2)
        if channels == 1:
            center_luma = center[:, 0]
            patch_luma = patches[:, 0]
            luma_diff = patch_luma - center_luma
            color_distance = luma_diff.square() / max(
                float(self.cfg['h']) ** 2, 1e-12)
        else:
            color_weights = image.new_tensor([0.114, 0.587, 0.299])
            center_luma = (center[:, :3] * color_weights.view(
                1, 3, 1, 1)).sum(dim=1)
            patch_luma = (patches[:, :3] * color_weights.view(
                1, 3, 1, 1)).sum(dim=1)
            luma_diff = patch_luma - center_luma
            center_blue = center[:, 0] - center_luma
            center_red = center[:, 2] - center_luma
            patch_blue = patches[:, 0] - patch_luma
            patch_red = patches[:, 2] - patch_luma
            color_scale = max(float(self.cfg['h_color']) ** 2, 1e-12)
            luma_scale = max(float(self.cfg['h']) ** 2, 1e-12)
            color_distance = (
                luma_diff.square() / luma_scale +
                (patch_blue - center_blue).square() / color_scale +
                (patch_red - center_red).square() / color_scale)
        offsets = self.torch.arange(
            kernel_size, device=image.device, dtype=image.dtype) - radius
        offset_y, offset_x = self.torch.meshgrid(
            offsets, offsets, indexing='ij')
        spatial_sigma = max(
            float(self.cfg['search_window_size']) / 6.0, 1.0)
        spatial_distance = (offset_x.square() + offset_y.square()).reshape(
            1, kernel_size * kernel_size, 1)
        weights = self.torch.exp(
            -0.5 * color_distance -
            0.5 * spatial_distance / (spatial_sigma * spatial_sigma))
        weighted = (patches * weights.unsqueeze(1)).sum(dim=2)
        result = weighted / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        return result.view(batch, channels, height, width)


class TorchTemporalFilter:
    def __init__(self, cfg: dict[str, Any], torch: Any):
        self.cfg = cfg
        self.torch = torch
        self.geometry_signature: tuple[int, int, bytes] | None = None
        self.prev: Any | None = None
        self.history: list[Any] = []

    @property
    def enabled(self) -> bool:
        return bool(self.cfg['enabled'])

    def reset(self) -> None:
        self.prev = None
        self.history = []

    def apply(
            self, disp: Any,
            geometry_signature: tuple[int, int, bytes] | None = None
            ) -> Any:
        if geometry_signature is not None and (
                geometry_signature != self.geometry_signature):
            self.reset()
        self.geometry_signature = geometry_signature
        if not self.enabled:
            return disp
        if self.cfg['method'] == 'median':
            return self._median(disp)
        return self._ema(disp)

    def _ema(self, disp: Any) -> Any:
        alpha = float(self.cfg['alpha'])
        if self.prev is None or self.prev.shape != disp.shape:
            self.prev = disp.clone()
            return disp
        result = alpha * disp + (1.0 - alpha) * self.prev
        valid = self.torch.isfinite(disp) & (disp > 0)
        result = self.torch.where(valid, result, self.prev)
        self.prev = result
        return result

    def _median(self, disp: Any) -> Any:
        if self.history and self.history[0].shape != disp.shape:
            self.history = []
        self.history.append(disp.clone())
        window = max(1, int(self.cfg['window']))
        if len(self.history) > window:
            self.history.pop(0)
        frames = self.torch.stack(self.history)
        valid = self.torch.isfinite(frames) & (frames > 0)
        counts = valid.sum(dim=0)
        ordered = self.torch.where(
            valid, frames, self.torch.full_like(frames, float('inf'))
        ).sort(dim=0).values
        upper = (counts // 2).clamp_min(0).long()
        lower = ((counts - 1) // 2).clamp_min(0).long()
        upper_values = ordered.gather(0, upper.unsqueeze(0)).squeeze(0)
        lower_values = ordered.gather(0, lower.unsqueeze(0)).squeeze(0)
        result = (lower_values + upper_values) * 0.5
        result = self.torch.where(
            counts > 0, result, self.torch.zeros_like(result))
        self.prev = result
        return result
