"""Single ordered pipeline executor.

The executor owns pipeline meaning.  It calls typed backend operations and
never branches on backend names or concrete implementation types.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TypeVar, cast

from .backends.base import ComputeBackend
from .contracts import (CapturedFrame, DenoiseOptions,
                         DepthOptions, DisparityFrame, DisparityOptions,
                         DownsampleOptions, MedianBlurOptions,
                         MetricDepthFrame, MorphCloseOptions, PipelinePlan,
                         PipelineStage, PointCloudFrame, RoiOptions, SignalKind,
                         StageKind, StereoGeometry, StereoPair, StereoResult,
                         TemporalOptions, UpsampleOptions)

T = TypeVar('T')


def resize_dimensions(width: int, height: int,
                      scale: float) -> tuple[int, int]:
    if width <= 0 or height <= 0:
        raise ValueError('resize source dimensions must be positive')
    return (max(1, int(width * scale + 0.5)),
            max(1, int(height * scale + 0.5)))


def disparity_input_size(plan: PipelinePlan, width: int,
                         height: int) -> tuple[int, int]:
    """Return the image extent entering the plan's disparity stage."""
    if width <= 0 or height <= 0:
        raise ValueError('capture dimensions must be positive')
    for stage in plan.stages:
        if stage.kind == StageKind.DOWNSAMPLE:
            downsample_options = cast(DownsampleOptions, stage.options)
            if downsample_options.enabled:
                width, height = resize_dimensions(
                    width, height, downsample_options.scale)
        elif (stage.kind == StageKind.ROI and
              stage.input_signal == SignalKind.IMAGE):
            roi_options = cast(RoiOptions, stage.options)
            if roi_options.enabled:
                if (roi_options.top + roi_options.bottom >= height or
                        roi_options.left + roi_options.right >= width):
                    raise ValueError(
                        'ROI edge distances must leave at least one pixel '
                        'in each dimension')
                width -= roi_options.left + roi_options.right
                height -= roi_options.top + roi_options.bottom
        elif stage.kind == StageKind.DISPARITY:
            return width, height
    raise ValueError('pipeline must contain exactly one disparity stage')


def _require_disparity(
        disparity: DisparityFrame | None) -> DisparityFrame:
    if disparity is None:
        raise RuntimeError('disparity stage has not produced a frame yet')
    return disparity


def _crop_options(options: RoiOptions, width: int,
                  height: int) -> tuple[int, int, int, int]:
    top, left = options.top, options.left
    right, bottom = options.right, options.bottom
    if (top + bottom >= height or left + right >= width):
        raise ValueError(
            'ROI edge distances must leave at least one pixel in each '
            'dimension')
    return top, left, right, bottom


def _options(stage: PipelineStage, _option_type: type[T]) -> T:
    return cast(T, stage.options)


class Pipeline:
    """Execute one compiled plan through one compute backend."""

    def __init__(self, plan: PipelinePlan, backend: ComputeBackend,
                 geometry: StereoGeometry):
        self.plan = plan
        self.backend = backend
        self.geometry = geometry

    def run(self, source: CapturedFrame | StereoPair) -> StereoResult:
        if isinstance(source, CapturedFrame):
            pair = self.backend.import_capture(source)
        else:
            pair = self.backend.import_pair(source)
        full_left = pair.left
        full_right = pair.right
        pair = self.backend.rectify(pair)
        left_rect = pair.left
        right_rect = pair.right
        color = pair.left
        disparity: DisparityFrame | None = None
        depth: MetricDepthFrame | None = None
        points: PointCloudFrame | None = None
        downsample: tuple[int, int, int, int] | None = None

        for stage in self.plan.stages:
            kind = stage.kind
            signal = stage.input_signal
            if kind == StageKind.CAPTURE:
                continue

            if kind == StageKind.DENOISING:
                denoise_options = _options(stage, DenoiseOptions)
                if signal == SignalKind.IMAGE:
                    pair = replace(
                        pair,
                        left=self.backend.denoise(
                            pair.left, denoise_options),
                        right=self.backend.denoise(
                            pair.right, denoise_options))
                    color = self.backend.denoise(color, denoise_options)
                elif signal == SignalKind.DISPARITY:
                    disparity = _require_disparity(disparity)
                    data = self.backend.denoise(
                        disparity.data, denoise_options)
                    disparity = DisparityFrame(
                        data, disparity.geometry,
                        self.backend.validity_mask(data))
                elif signal == SignalKind.DEPTH:
                    if depth is None:
                        raise RuntimeError('depth stage has not run yet')
                    data = self.backend.denoise(depth.data, denoise_options)
                    depth = MetricDepthFrame(
                        data, depth.geometry,
                        self.backend.validity_mask(data))
                else:
                    raise ValueError('denoising requires a 2D signal')
                continue

            if kind == StageKind.MEDIAN_BLUR:
                median_options = _options(stage, MedianBlurOptions)
                if signal == SignalKind.IMAGE:
                    pair = replace(
                        pair,
                        left=self.backend.median_blur(
                            pair.left, median_options),
                        right=self.backend.median_blur(
                            pair.right, median_options))
                    color = self.backend.median_blur(color, median_options)
                elif signal == SignalKind.DISPARITY:
                    disparity = _require_disparity(disparity)
                    data = self.backend.median_blur(
                        disparity.data, median_options)
                    disparity = DisparityFrame(
                        data, disparity.geometry,
                        self.backend.validity_mask(data))
                elif signal == SignalKind.DEPTH:
                    if depth is None:
                        raise RuntimeError('depth stage has not run yet')
                    data = self.backend.median_blur(
                        depth.data, median_options)
                    depth = MetricDepthFrame(
                        data, depth.geometry,
                        self.backend.validity_mask(data))
                else:
                    raise ValueError('median_blur requires a 2D signal')
                continue

            if kind == StageKind.DOWNSAMPLE:
                downsample_options = _options(stage, DownsampleOptions)
                if not downsample_options.enabled:
                    continue
                width, height = pair.geometry.width, pair.geometry.height
                target_width, target_height = resize_dimensions(
                    width, height, downsample_options.scale)
                downsample = (width, height, target_width, target_height)
                pair = self.backend.resize_pair(
                    pair, target_width, target_height)
                color = self.backend.resize_buffer(
                    color, target_width, target_height)
                continue

            if kind == StageKind.DISPARITY:
                disparity = self.backend.match(
                    pair, _options(stage, DisparityOptions))
                continue

            if kind == StageKind.UPSAMPLE:
                upsample_options = _options(stage, UpsampleOptions)
                if not upsample_options.enabled or downsample is None:
                    continue
                disparity = _require_disparity(disparity)
                source_width, source_height, target_width, target_height = (
                    downsample)
                ratio_x = source_width / target_width
                ratio_y = source_height / target_height
                width = max(
                    1, int(disparity.geometry.width * ratio_x + 0.5))
                height = max(
                    1, int(disparity.geometry.height * ratio_y + 0.5))
                disparity = self.backend.resize_disparity(
                    disparity, width, height)
                color = self.backend.resize_buffer(color, width, height)
                continue

            if kind == StageKind.MORPH_CLOSE:
                disparity = self.backend.morph_close(
                    _require_disparity(disparity),
                    _options(stage, MorphCloseOptions))
                continue

            if kind == StageKind.TEMPORAL:
                disparity = self.backend.temporal(
                    stage.id, _require_disparity(disparity),
                    _options(stage, TemporalOptions))
                continue

            if kind == StageKind.ROI:
                roi_options = _options(stage, RoiOptions)
                if not roi_options.enabled:
                    continue
                if signal == SignalKind.IMAGE:
                    top, left, right, bottom = _crop_options(
                        roi_options, pair.geometry.width,
                        pair.geometry.height)
                    width = pair.geometry.width - left - right
                    height = pair.geometry.height - top - bottom
                    pair = replace(
                        pair,
                        left=self.backend.crop(
                            pair.left, top, left, right, bottom),
                        right=self.backend.crop(
                            pair.right, top, left, right, bottom),
                        geometry=pair.geometry.translated(
                            left, top, width, height))
                    color = self.backend.crop(
                        color, top, left, right, bottom)
                elif signal == SignalKind.DISPARITY:
                    disparity = _require_disparity(disparity)
                    top, left, right, bottom = _crop_options(
                        roi_options, disparity.geometry.width,
                        disparity.geometry.height)
                    data = self.backend.crop(
                        disparity.data, top, left, right, bottom)
                    validity = (None if disparity.validity is None else
                                self.backend.crop(
                                    disparity.validity, top, left, right,
                                    bottom))
                    width = disparity.geometry.width - left - right
                    height = disparity.geometry.height - top - bottom
                    disparity = DisparityFrame(
                        data,
                        disparity.geometry.translated(
                            left, top, width, height),
                        validity)
                    color = self.backend.crop(
                        color, top, left, right, bottom)
                elif signal == SignalKind.DEPTH:
                    if depth is None:
                        raise RuntimeError('depth stage has not run yet')
                    top, left, right, bottom = _crop_options(
                        roi_options, depth.geometry.width,
                        depth.geometry.height)
                    data = self.backend.crop(
                        depth.data, top, left, right, bottom)
                    validity = (None if depth.validity is None else
                                self.backend.crop(
                                    depth.validity, top, left, right,
                                    bottom))
                    width = depth.geometry.width - left - right
                    height = depth.geometry.height - top - bottom
                    depth = MetricDepthFrame(
                        data, depth.geometry.translated(
                            left, top, width, height), validity)
                elif signal == SignalKind.POINTCLOUD:
                    if points is None:
                        raise RuntimeError(
                            'point-cloud stage has not run yet')
                    points = self.backend.filter_points(points, roi_options)
                else:
                    raise ValueError('ROI must follow a signal-producing stage')
                continue

            if kind == StageKind.DEPTH:
                disparity = _require_disparity(disparity)
                if _options(stage, DepthOptions).mode == 'image':
                    depth = self.backend.metric_depth(
                        disparity, self.geometry)
                else:
                    points = self.backend.reproject(
                        disparity, self.geometry)
                continue

            raise ValueError(f'unknown pipeline stage: {kind.value}')

        disparity = _require_disparity(disparity)
        return StereoResult(
            left=full_left,
            right=full_right,
            left_rect=left_rect,
            right_rect=right_rect,
            color=color,
            disparity=disparity,
            depth=depth,
            points=points)

    def reset(self) -> None:
        self.backend.reset()

    def synchronize(self) -> None:
        self.backend.synchronize()

    def close(self) -> None:
        self.backend.close()
