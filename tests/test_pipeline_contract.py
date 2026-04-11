from __future__ import annotations

import copy
from typing import Any, cast

import pytest

from stereoscopia.config import (backend_name, compile_backend_options,
                                 load_config, pipeline_plan)
from stereoscopia.contracts import (DenoiseOptions, DisparityOptions,
                                     MedianBlurOptions, OpenCvGpuOptions,
                                     SignalKind, StageKind, TemporalOptions)

from .synthetic import scenario_config


def pipeline(*stages: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        'backend': {'name': 'opencv_cpu'},
        'pipeline': [{name: options} for name, options in stages],
        'calibration': {},
    }


def capture() -> tuple[str, dict[str, Any]]:
    return 'capture', {'width': 64, 'height': 48, 'fps': 30, 'fourcc': 'YUYV'}


def disparity() -> tuple[str, dict[str, Any]]:
    return 'disparity', {'num_disparities': 64, 'block_size': 7}


def depth(mode: str = 'image') -> tuple[str, dict[str, Any]]:
    return 'depth', {'mode': mode, 'max_depth': 5.0}


def test_shipped_configs_compile() -> None:
    for path in ('config.json', 'config.cuda.json'):
        cfg = load_config(path)
        plan = pipeline_plan(cfg)
        assert plan.capture.kind == StageKind.CAPTURE
        assert plan.disparity.kind == StageKind.DISPARITY
        assert plan.depth.kind == StageKind.DEPTH
        options = compile_backend_options(cfg)
        assert options.name == backend_name(cfg)


def test_missing_enabled_defaults_to_false() -> None:
    cfg = pipeline(
        capture(),
        ('denoising', {'h': 2.0}),
        ('median_blur', {'ksize': 3}),
        disparity(),
        ('temporal', {'method': 'ema', 'alpha': 0.5, 'window': 3}),
        depth())
    plan = pipeline_plan(cfg)
    for kind in (StageKind.DENOISING, StageKind.MEDIAN_BLUR,
                 StageKind.TEMPORAL):
        options = cast(
            DenoiseOptions | MedianBlurOptions | TemporalOptions,
            plan.one(kind).options)
        assert options.enabled is False


def test_stage_ids_are_unique_and_stable() -> None:
    cfg = pipeline(
        capture(),
        ('roi', {'enabled': True, 'top': 1, 'left': 1,
                 'right': 1, 'bottom': 1}),
        disparity(),
        ('roi', {'enabled': True, 'top': 1, 'left': 1,
                 'right': 1, 'bottom': 1}),
        depth())
    plan = pipeline_plan(cfg)
    ids = [stage.id for stage in plan.stages]
    assert len(ids) == len(set(ids))
    assert ids == [f'{stage.kind.value}:{index}'
                   for index, stage in enumerate(plan.stages)]
    rois = plan.of_kind(StageKind.ROI)
    assert [stage.input_signal for stage in rois] == [
        SignalKind.IMAGE, SignalKind.DISPARITY]


def test_repeated_effects_remain_distinct() -> None:
    roi = {'enabled': True, 'top': 2, 'left': 3, 'right': 4, 'bottom': 5}
    cfg = pipeline(
        capture(),
        ('denoising', {'enabled': True, 'h': 1.0}),
        ('denoising', {'enabled': True, 'h': 2.0}),
        ('roi', roi),
        disparity(),
        ('roi', roi),
        depth())
    plan = pipeline_plan(cfg)
    denoising = plan.of_kind(StageKind.DENOISING)
    assert len(denoising) == 2
    assert cast(DenoiseOptions, denoising[0].options).h == 1.0
    assert cast(DenoiseOptions, denoising[1].options).h == 2.0
    assert len(plan.rois) == 2


@pytest.mark.parametrize('cfg, message', [
    (pipeline(('capture', {'bogus': 1}), disparity(), depth()),
     'unknown option'),
    (pipeline(('capturex', {}), disparity(), depth()), 'unknown pipeline stage'),
    (pipeline(capture(), disparity()), 'exactly one depth'),
    (pipeline(capture(), capture(), disparity(), depth()),
     'only appear once'),
    (pipeline(capture(), depth('image'), disparity()),
     'depth must follow disparity'),
    (pipeline(capture(), ('morph_close', {'enabled': True}),
              disparity(), depth()),
     'morph_close requires the disparity signal'),
    (pipeline(capture(), ('upsample', {'enabled': True}), disparity(), depth()),
     'upsample requires the disparity signal'),
    (pipeline(capture(), disparity(),
              ('downsample', {'enabled': True}), depth()),
     'downsample requires the image signal'),
    (pipeline(capture(), disparity(), depth('pointcloud'),
              ('denoising', {'enabled': True})),
     'requires a 2D signal'),
])
def test_invalid_pipelines_fail(cfg: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        pipeline_plan(cfg)


def test_pointcloud_effects_are_rejected() -> None:
    cfg = pipeline(
        capture(),
        disparity(),
        depth('pointcloud'),
        ('denoising', {'enabled': True}))
    with pytest.raises(ValueError, match='requires a 2D signal'):
        pipeline_plan(cfg)


def test_pointcloud_roi_requires_bounds() -> None:
    cfg = pipeline(
        capture(),
        disparity(),
        depth('pointcloud'),
        ('roi', {'enabled': True, 'top': 1, 'left': 1,
                 'right': 1, 'bottom': 1}))
    with pytest.raises(ValueError, match='requires inclusive XYZ'):
        pipeline_plan(cfg)


def test_image_roi_rejects_pointcloud_bounds() -> None:
    cfg = pipeline(
        capture(),
        ('roi', {'enabled': True, 'min': [-1, -1, -1], 'max': [1, 1, 1]}),
        disparity(), depth())
    with pytest.raises(ValueError, match='uses top/left/right/bottom'):
        pipeline_plan(cfg)


def test_disabled_pointcloud_roi_is_tolerated() -> None:
    cfg = pipeline(
        capture(),
        disparity(),
        depth('pointcloud'),
        ('roi', {'enabled': False, 'top': 1, 'left': 1,
                 'right': 1, 'bottom': 1}))
    assert len(pipeline_plan(cfg).stages) == 4


def test_singleton_stages_reject_repeats() -> None:
    cases = [
        [capture(), capture(), disparity(), depth()],
        [capture(), ('downsample', {'enabled': True}),
         ('downsample', {'enabled': True}), disparity(), depth()],
        [capture(), disparity(), disparity(), depth()],
        [capture(), disparity(), ('upsample', {'enabled': True}),
         ('upsample', {'enabled': True}), depth()],
        [capture(), disparity(), depth(), depth()],
    ]
    for stages in cases:
        with pytest.raises(ValueError, match='only appear once'):
            pipeline_plan(pipeline(*stages))


def test_backend_options_are_typed_and_validated() -> None:
    cfg = scenario_config('baseline')
    cfg['backend'] = {
        'name': 'opencv_gpu',
        'opencv_gpu': {'mode': 'hh', 'p1': 12, 'p2': 130},
    }
    options = compile_backend_options(cfg)
    assert options.opencv_gpu == OpenCvGpuOptions('hh', 12, 130)

    bad = copy.deepcopy(cfg)
    bad['backend']['opencv_gpu']['unknown'] = 1
    with pytest.raises(ValueError, match='unknown option'):
        compile_backend_options(bad)

    s2m2 = copy.deepcopy(cfg)
    s2m2['backend'] = {
        'name': 'pytorch_s2m2',
        'pytorch_s2m2': {'device': 'cuda:1', 'mixed_precision': False},
    }
    options = compile_backend_options(s2m2)
    assert options.pytorch_s2m2.device == 'cuda:1'
    assert options.pytorch_s2m2.mixed_precision is False

    invalid_device = copy.deepcopy(s2m2)
    invalid_device['backend']['pytorch_s2m2']['device'] = 'cpu'
    with pytest.raises(ValueError, match='cuda:N'):
        compile_backend_options(invalid_device)


def test_validation_ranges() -> None:
    with pytest.raises(ValueError, match='num_disparities'):
        DisparityOptions(num_disparities=0)
    with pytest.raises(ValueError, match='block_size'):
        DisparityOptions(block_size=4)
    cfg = pipeline(
        capture(),
        ('downsample', {'enabled': True, 'scale': 1.0}),
        disparity(), depth())
    with pytest.raises(ValueError, match='between 0 and 1'):
        pipeline_plan(cfg)
