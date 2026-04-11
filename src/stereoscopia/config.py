"""Host configuration parsing and validation.

Configuration is compiled exactly once into immutable stage options and a
linear :class:`~stereoscopia.contracts.PipelinePlan`.  Backends never receive
the host configuration dictionary or re-interpret pipeline order.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, Mapping

from .contracts import (BackendOptions, CaptureOptions, DepthOptions,
                        DenoiseOptions, DisparityOptions, DownsampleOptions,
                        MedianBlurOptions, MorphCloseOptions,
                        OpenCvGpuOptions, PipelinePlan, PipelineStage,
                        RoiOptions, S2M2Options, SignalKind, StageOptions,
                        StageKind, TemporalOptions, UpsampleOptions,
                        reject_unknown)

SINGLETON_STAGES = {
    StageKind.CAPTURE, StageKind.DOWNSAMPLE, StageKind.DISPARITY,
    StageKind.UPSAMPLE, StageKind.DEPTH}


def load_config(path: str | Path = 'config.json') -> dict[str, Any]:
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def save_config(path: str | Path, cfg: Mapping[str, Any]) -> None:
    target = Path(path)
    temporary = target.with_name(f'.{target.name}.tmp')
    data = json.dumps(cfg, indent=2) + '\n'
    try:
        temporary.write_text(data, encoding='utf-8')
        os.replace(temporary, target)
    except OSError:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise


def backend_name(cfg: Mapping[str, Any], override: str | None = None) -> str:
    if override:
        return override
    backend = cfg.get('backend', 'opencv_cpu')
    if isinstance(backend, str):
        return backend
    return str(backend.get('name', 'opencv_cpu'))


def _parse_capture(raw: Mapping[str, Any]) -> CaptureOptions:
    reject_unknown(
        raw, {'index', 'width', 'height', 'fps', 'fourcc'}, 'capture')
    return CaptureOptions(
        index=int(raw.get('index', 0)),
        width=int(raw.get('width', 640)),
        height=int(raw.get('height', 240)),
        fps=float(raw.get('fps', 30.0)),
        fourcc=str(raw.get('fourcc', 'YUYV')).upper())


def _parse_denoising(raw: Mapping[str, Any]) -> DenoiseOptions:
    reject_unknown(raw, {
        'enabled', 'h', 'h_color', 'template_window_size',
        'search_window_size'}, 'denoising')
    return DenoiseOptions(
        enabled=bool(raw.get('enabled', False)),
        h=float(raw.get('h', 3.0)),
        h_color=float(raw.get('h_color', 3.0)),
        template_window_size=int(raw.get('template_window_size', 7)),
        search_window_size=int(raw.get('search_window_size', 21)))


def _parse_downsample(raw: Mapping[str, Any]) -> DownsampleOptions:
    reject_unknown(raw, {'enabled', 'scale'}, 'downsample')
    return DownsampleOptions(
        enabled=bool(raw.get('enabled', False)),
        scale=float(raw.get('scale', 0.5)))


def _parse_disparity(raw: Mapping[str, Any]) -> DisparityOptions:
    reject_unknown(raw, {
        'window', 'display', 'min_disparity', 'num_disparities',
        'block_size', 'uniqueness_ratio', 'luma_prefilter',
        'speckle_window_size',
        'speckle_range', 'disp12_max_diff'}, 'disparity')
    return DisparityOptions(
        window=str(raw.get('window', 'disparity')),
        display=str(raw.get('display', 'heatmap')),
        min_disparity=int(raw.get('min_disparity', 0)),
        num_disparities=int(raw.get('num_disparities', 64)),
        block_size=int(raw.get('block_size', 7)),
        uniqueness_ratio=int(raw.get('uniqueness_ratio', 10)),
        luma_prefilter=str(raw.get('luma_prefilter', 'none')),
        speckle_window_size=int(raw.get('speckle_window_size', 100)),
        speckle_range=int(raw.get('speckle_range', 2)),
        disp12_max_diff=int(raw.get('disp12_max_diff', 1)))


def _parse_upsample(raw: Mapping[str, Any]) -> UpsampleOptions:
    reject_unknown(raw, {'enabled'}, 'upsample')
    return UpsampleOptions(enabled=bool(raw.get('enabled', False)))


def _parse_median_blur(raw: Mapping[str, Any]) -> MedianBlurOptions:
    reject_unknown(raw, {'enabled', 'ksize'}, 'median_blur')
    return MedianBlurOptions(
        enabled=bool(raw.get('enabled', False)),
        ksize=int(raw.get('ksize', 7)))


def _parse_morph_close(raw: Mapping[str, Any]) -> MorphCloseOptions:
    reject_unknown(raw, {'enabled', 'kernel_size', 'iterations'}, 'morph_close')
    return MorphCloseOptions(
        enabled=bool(raw.get('enabled', False)),
        kernel_size=int(raw.get('kernel_size', 5)),
        iterations=int(raw.get('iterations', 1)))


def _parse_temporal(raw: Mapping[str, Any]) -> TemporalOptions:
    reject_unknown(raw, {'enabled', 'method', 'alpha', 'window'}, 'temporal')
    return TemporalOptions(
        enabled=bool(raw.get('enabled', False)),
        method=str(raw.get('method', 'ema')),
        alpha=float(raw.get('alpha', 0.5)),
        window=int(raw.get('window', 5)))


def _parse_depth(raw: Mapping[str, Any]) -> DepthOptions:
    reject_unknown(
        raw, {'window', 'mode', 'display', 'max_depth'}, 'depth')
    return DepthOptions(
        window=str(raw.get('window', 'depth')),
        mode=str(raw.get('mode', 'image')),
        display=str(raw.get('display', 'grayscale')),
        max_depth=float(raw.get('max_depth', 5.0)))


def _parse_xyz(value: Any) -> tuple[float, float, float]:
    values = [float(item) for item in value]
    if len(values) != 3:
        raise ValueError('ROI bounds must be XYZ triples')
    return values[0], values[1], values[2]


def _parse_roi(raw: Mapping[str, Any]) -> RoiOptions:
    reject_unknown(
        raw, {'enabled', 'top', 'left', 'right', 'bottom', 'min', 'max'},
        'roi')
    minimum = raw.get('min')
    maximum = raw.get('max')
    minimum = _parse_xyz(minimum) if minimum is not None else None
    maximum = _parse_xyz(maximum) if maximum is not None else None
    return RoiOptions(
        enabled=bool(raw.get('enabled', False)),
        top=int(raw.get('top', 0)),
        left=int(raw.get('left', 0)),
        right=int(raw.get('right', 0)),
        bottom=int(raw.get('bottom', 0)),
        min=minimum,
        max=maximum)


_PARSERS: dict[StageKind, Callable[[Mapping[str, Any]], StageOptions]] = {
    StageKind.CAPTURE: _parse_capture,
    StageKind.DENOISING: _parse_denoising,
    StageKind.DOWNSAMPLE: _parse_downsample,
    StageKind.DISPARITY: _parse_disparity,
    StageKind.UPSAMPLE: _parse_upsample,
    StageKind.MEDIAN_BLUR: _parse_median_blur,
    StageKind.MORPH_CLOSE: _parse_morph_close,
    StageKind.TEMPORAL: _parse_temporal,
    StageKind.DEPTH: _parse_depth,
    StageKind.ROI: _parse_roi,
}

_TWO_D_SIGNALS = {SignalKind.IMAGE, SignalKind.DISPARITY, SignalKind.DEPTH}


def _stage_signal(
        kind: StageKind, options: Any,
        current: SignalKind | None) -> tuple[SignalKind | None, SignalKind | None]:
    if kind == StageKind.CAPTURE:
        if current is not None:
            raise ValueError('capture must be the first pipeline stage')
        return None, SignalKind.IMAGE
    if current is None:
        raise ValueError(f'{kind.value} must follow capture')

    if kind in (StageKind.DENOISING, StageKind.MEDIAN_BLUR):
        if current not in _TWO_D_SIGNALS:
            raise ValueError(f'{kind.value} requires a 2D signal')
        return current, current
    if kind == StageKind.DOWNSAMPLE:
        if current != SignalKind.IMAGE:
            raise ValueError('downsample requires the image signal')
        return current, current
    if kind == StageKind.DISPARITY:
        if current != SignalKind.IMAGE:
            raise ValueError('disparity must follow the image signal')
        return current, SignalKind.DISPARITY
    if kind == StageKind.UPSAMPLE:
        if current != SignalKind.DISPARITY:
            raise ValueError('upsample requires the disparity signal')
        return current, current
    if kind in (StageKind.MORPH_CLOSE, StageKind.TEMPORAL):
        if current != SignalKind.DISPARITY:
            raise ValueError(f'{kind.value} requires the disparity signal')
        return current, current
    if kind == StageKind.DEPTH:
        if current != SignalKind.DISPARITY:
            raise ValueError('depth must follow disparity')
        output = (SignalKind.DEPTH if options.mode == 'image'
                  else SignalKind.POINTCLOUD)
        return current, output
    if kind == StageKind.ROI:
        if options.enabled:
            options.validate_for(current)
        return current, current
    raise ValueError(f'unknown pipeline stage: {kind.value}')


def pipeline_plan(cfg: Mapping[str, Any]) -> PipelinePlan:
    pipeline = cfg.get('pipeline')
    if not isinstance(pipeline, list):
        raise ValueError('pipeline must be an array of stage objects')

    stages: list[PipelineStage] = []
    current: SignalKind | None = None
    counts: dict[StageKind, int] = {}
    for index, entry in enumerate(pipeline):
        if not isinstance(entry, dict) or len(entry) != 1:
            raise ValueError(
                'each pipeline entry must contain exactly one stage')
        name, raw_options = next(iter(entry.items()))
        try:
            kind = StageKind(name)
        except ValueError:
            raise ValueError(f'unknown pipeline stage: {name}') from None
        if not isinstance(raw_options, dict):
            raise ValueError(f'pipeline stage {name} must be an object')
        options = _PARSERS[kind](raw_options)
        if kind in SINGLETON_STAGES and counts.get(kind, 0) >= 1:
            raise ValueError(
                f'pipeline stage {name} can only appear once')
        input_signal, output_signal = _stage_signal(kind, options, current)
        counts[kind] = counts.get(kind, 0) + 1
        stages.append(PipelineStage(
            f'{kind.value}:{index}', kind, options,
            input_signal, output_signal))
        current = output_signal

    for kind in (StageKind.CAPTURE, StageKind.DISPARITY, StageKind.DEPTH):
        if counts.get(kind, 0) != 1:
            raise ValueError(
                f'pipeline must contain exactly one {kind.value} stage')
    depth_index = next(
        index for index, stage in enumerate(stages)
        if stage.kind == StageKind.DEPTH)
    disparity_index = next(
        index for index, stage in enumerate(stages)
        if stage.kind == StageKind.DISPARITY)
    if disparity_index >= depth_index:
        raise ValueError('pipeline order must place disparity before depth')
    return PipelinePlan(tuple(stages))


def compile_backend_options(
        cfg: Mapping[str, Any], name: str | None = None) -> BackendOptions:
    resolved = name or backend_name(cfg)
    backend = cfg.get('backend', {})
    if isinstance(backend, str):
        backend = {}
    if not isinstance(backend, dict):
        raise ValueError('backend must be a string or an object')
    section = backend.get(resolved, {})
    if not isinstance(section, dict):
        raise ValueError(f'backend.{resolved} must be an object')

    opencv_gpu = OpenCvGpuOptions()
    if resolved == 'opencv_gpu':
        reject_unknown(section, {'mode', 'p1', 'p2'}, 'backend.opencv_gpu')
        opencv_gpu = OpenCvGpuOptions(
            mode=str(section.get('mode', 'hh4')),
            p1=int(section.get('p1', 10)),
            p2=int(section.get('p2', 120)))
    elif section and resolved != 'pytorch_s2m2':
        raise ValueError(
            f'backend.{resolved} does not accept configuration options')

    s2m2_section = backend.get('pytorch_s2m2', {})
    if not isinstance(s2m2_section, dict):
        raise ValueError('backend.pytorch_s2m2 must be an object')
    reject_unknown(
        s2m2_section, {'checkpoint', 'device', 'mixed_precision'},
        'backend.pytorch_s2m2')
    s2m2 = S2M2Options(
        checkpoint=str(s2m2_section.get('checkpoint', '')),
        device=str(s2m2_section.get('device', 'cuda:0')),
        mixed_precision=bool(s2m2_section.get('mixed_precision', True)))
    return BackendOptions(resolved, opencv_gpu, s2m2)
