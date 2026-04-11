from __future__ import annotations

import argparse
import importlib
import re
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import pytest

from stereoscopia.backends.metal import MetalImage
from stereoscopia.backends.presentation.metal import MetalPointCloudViewer
from stereoscopia.calibration import build_geometry
from stereoscopia.config import pipeline_plan
from stereoscopia.contracts import TemporalOptions

from .synthetic import (CAPTURE_WIDTH, FRAME_HEIGHT, load_saved_frames,
                        scenario_config)
from .test_accelerator_backends import create_accelerator
from .runtime import stereo_pair

pytestmark = [pytest.mark.performance, pytest.mark.hardware]

REPO_ROOT = Path(__file__).resolve().parents[1]
METAL_SOURCE = REPO_ROOT / 'src/stereoscopia/backends/metal.py'
REFERENCE_COMMIT = '8f1d8a0fe2795160da9ee7bea3c055219734a3f9'
DEFAULT_SIZES = ((320, 240), (800, 300), (1920, 540))
DEFAULT_BLOCK_SIZES = (7, 15, 31)
DEFAULT_DISPARITIES = (64,)
DEFAULT_REPEATS = 31
WARMUP_REPEATS = 5

TARGET_FPS = 30.0
MAX_KERNEL_SECONDS = 1.0 / TARGET_FPS
MAX_WALL_FALLBACK_SECONDS = 0.25
REPEATS = 7


@dataclass
class MetalRuntime:
    backend: Any
    left: np.ndarray
    right: np.ndarray
    pair: Any
    rgb: MetalImage
    left_rect: Any
    right_rect: Any
    disparity: Any
    points: Any
    viewer: Any


class QueueRecorder:
    def __init__(self, queue: Any) -> None:
        self.queue = queue
        self.commands: list[Any] = []

    def commandBuffer(self) -> Any:
        command = self.queue.commandBuffer()
        self.commands.append(command)
        return command

    def __getattr__(self, name: str) -> Any:
        return getattr(self.queue, name)


@pytest.fixture(scope='module')
def metal_runtime() -> Iterator[MetalRuntime]:
    cfg = scenario_config('baseline')
    cfg['backend'] = {'name': 'metal'}
    plan = pipeline_plan(cfg)
    geometry = build_geometry(
        cfg['calibration'], CAPTURE_WIDTH, FRAME_HEIGHT)
    backend = create_accelerator('metal', cfg, geometry, plan)
    try:
        left, right = load_saved_frames()
        pair = backend.import_pair(stereo_pair(left, right))
        pair = backend.rectify(pair)
        disparity = backend.match(pair, plan.disparity_options)
        points = backend.reproject(disparity, geometry)
        rgb_host = np.repeat(left[..., None], 3, axis=2)
        rgb = MetalImage(
            backend._upload_array(rgb_host), left.shape[1], left.shape[0], 3,
            np.dtype(np.uint8))
        viewer = MetalPointCloudViewer(cfg['viewer_3d'])
        viewer.source = backend._image(pair.left)
        yield MetalRuntime(
            backend=backend, left=left, right=right, pair=pair, rgb=rgb,
            left_rect=pair.left, right_rect=pair.right,
            disparity=disparity, points=points, viewer=viewer)
    finally:
        backend.close()


def rectify(runtime: MetalRuntime) -> None:
    runtime.backend.rectify(runtime.pair)


def rectify_rgb(runtime: MetalRuntime) -> None:
    backend = runtime.backend
    backend._rectify_buffer(
        runtime.rgb.buffer, runtime.rgb.width, runtime.rgb.height, 3, 0,
        backend.left_map_x, backend.left_map_y)


def stereo_sad(runtime: MetalRuntime) -> None:
    backend = runtime.backend
    backend._compute_disparity(
        backend._image(runtime.left_rect),
        backend._image(runtime.right_rect))


def filter_u8(runtime: MetalRuntime) -> None:
    runtime.backend._filter(
        runtime.backend._image(runtime.left_rect), 0, 5)


def filter_f32(runtime: MetalRuntime) -> None:
    runtime.backend._filter(
        runtime.backend._image(runtime.disparity.data), 1, 7, 3.0, 21.0)


def resize_u8(runtime: MetalRuntime) -> None:
    runtime.backend._resize(
        runtime.backend._image(runtime.left_rect), 160, 120)


def resize_f32(runtime: MetalRuntime) -> None:
    runtime.backend._resize(
        runtime.backend._image(runtime.disparity.data), 160, 120)


def scale_f32(runtime: MetalRuntime) -> None:
    runtime.backend._scale_disparity(
        runtime.backend._image(runtime.disparity.data), 0.5)


def reproject(runtime: MetalRuntime) -> None:
    runtime.backend.reproject(runtime.disparity, runtime.backend.geometry)


def rgb_to_luma(runtime: MetalRuntime) -> None:
    runtime.backend._to_luma(runtime.rgb)


def image_to_rgb(runtime: MetalRuntime) -> None:
    runtime.backend.render_image(runtime.left_rect, 'rgb')


def visualize_luma(runtime: MetalRuntime) -> None:
    runtime.backend.render_image(runtime.left_rect, 'heatmap')


def visualize_scalar(runtime: MetalRuntime) -> None:
    runtime.backend._rgb_image(
        runtime.backend._image(runtime.disparity.data), 'grayscale')


def crop(runtime: MetalRuntime) -> None:
    runtime.backend._crop_image(
        runtime.backend._image(runtime.left_rect), 8, 8, 8, 8)


def temporal_ema(runtime: MetalRuntime) -> None:
    runtime.backend.temporal(
        'temporal:0', runtime.disparity,
        TemporalOptions(enabled=True, method='ema', alpha=0.5))


def temporal_median(runtime: MetalRuntime) -> None:
    runtime.backend.temporal(
        'temporal:1', runtime.disparity,
        TemporalOptions(enabled=True, method='median', window=5))


def point_cloud(runtime: MetalRuntime) -> None:
    runtime.backend.render_pointcloud(runtime.points, runtime.viewer)


OPERATIONS: dict[str, Callable[[MetalRuntime], None]] = {
    'rectify_luma': rectify,
    'rectify_rgb': rectify_rgb,
    'stereo_sad': stereo_sad,
    'filter_u8': filter_u8,
    'filter_f32': filter_f32,
    'resize_u8': resize_u8,
    'resize_f32': resize_f32,
    'scale_f32': scale_f32,
    'reproject_points': reproject,
    'rgb_to_luma': rgb_to_luma,
    'image_to_rgb': image_to_rgb,
    'visualize_luma': visualize_luma,
    'visualize_scalar': visualize_scalar,
    'crop_bytes': crop,
    'temporal_ema': temporal_ema,
    'temporal_median': temporal_median,
    'point_cloud': point_cloud,
}


def command_gpu_seconds(command: Any) -> float:
    error = command.error()
    if error is not None:
        raise RuntimeError(f'Metal command failed: {error}')
    return max(
        0.0, float(command.GPUEndTime()) - float(command.GPUStartTime()))


def measure(backend: Any,
            operation: Callable[[], Any]) -> tuple[float, float, int, bool]:
    operation()
    gpu_times: list[float] = []
    wall_times: list[float] = []
    command_counts: list[int] = []
    for _ in range(REPEATS):
        recorder = QueueRecorder(backend.queue)
        backend.queue = recorder
        started = perf_counter()
        try:
            operation()
        finally:
            backend.queue = recorder.queue
        wall_times.append(perf_counter() - started)
        command_counts.append(len(recorder.commands))
        gpu_times.append(sum(
            command_gpu_seconds(command) for command in recorder.commands))
    gpu = float(np.median(gpu_times))
    return (
        gpu, float(np.median(wall_times)),
        int(np.median(command_counts)), gpu > 0)




@pytest.mark.parametrize('name', tuple(OPERATIONS))
def test_metal_kernel_runtime(
        metal_runtime: MetalRuntime, name: str,
        record_property: Callable[[str, object], None]) -> None:
    gpu, wall, commands, gpu_available = measure(
        metal_runtime.backend, lambda: OPERATIONS[name](metal_runtime))
    measured = gpu if gpu_available else wall
    budget = MAX_KERNEL_SECONDS if gpu_available else MAX_WALL_FALLBACK_SECONDS
    record_property('kernel', name)
    record_property('gpu_seconds', gpu)
    record_property('wall_seconds', wall)
    record_property('commands', commands)
    print(
        f'{name}: GPU {gpu * 1e3:.3f} ms, wall {wall * 1e3:.3f} ms, '
        f'{commands} command(s)')

    limit_ms = budget * 1e3
    assert commands >= 1
    assert measured <= budget, (
        f'{name} took {measured * 1e3:.3f} ms, exceeding {limit_ms:.1f} ms')


@dataclass(frozen=True)
class SadBenchmarkStats:
    gpu_seconds: float | None
    wall_seconds: float
    output: np.ndarray


def shader_text(text: str, label: str) -> str:
    match = re.search(r"_SHADER = r'''(.*?)'''", text, re.S)
    if match is None:
        raise SystemExit(f'could not find _SHADER in {label}')
    return match.group(1)


def working_tree_shader() -> str:
    try:
        text = METAL_SOURCE.read_text()
    except OSError as exc:
        raise SystemExit(f'could not read {METAL_SOURCE}: {exc}') from exc
    return shader_text(text, str(METAL_SOURCE))


def git_shader(ref: str) -> str:
    command = [
        'git', 'show',
        f'{ref}:src/stereoscopia/backends/metal.py']
    try:
        result = subprocess.run(
            command, cwd=REPO_ROOT, capture_output=True, text=True,
            check=False)
    except OSError as exc:
        raise SystemExit(f'could not run git: {exc}') from exc
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise SystemExit(f'could not load revision {ref}: {detail}')
    return shader_text(result.stdout, ref)


def sad_shader(source: str) -> str:
    parameters = source.find('struct Parameters')
    kernel = source.find('kernel void stereo_sad', parameters)
    if parameters < 0 or kernel < 0:
        raise SystemExit('could not find stereo_sad in the shader source')
    brace = source.find('{', kernel)
    if brace < 0:
        raise SystemExit('could not find the stereo_sad kernel body')
    depth = 0
    for index in range(brace, len(source)):
        if source[index] == '{':
            depth += 1
        elif source[index] == '}':
            depth -= 1
            if depth == 0:
                body = source[parameters:index + 1]
                return f'using namespace metal;\n\n{body}\n'
    raise SystemExit('unterminated stereo_sad kernel')


def create_metal_context() -> tuple[Any, Any, Any]:
    try:
        metal = importlib.import_module('Metal')
    except ImportError as exc:
        raise SystemExit(
            'Metal is unavailable; install the metal extra') from exc
    device = metal.MTLCreateSystemDefaultDevice()
    if device is None:
        raise SystemExit('no Metal device is available')
    queue = device.newCommandQueue()
    if queue is None:
        raise SystemExit('could not create a Metal command queue')
    return metal, device, queue


def compile_sad(device: Any, source: str) -> Any:
    library, error = device.newLibraryWithSource_options_error_(
        source, None, None)
    if library is None:
        raise SystemExit(f'could not compile stereo_sad: {error}')
    function = library.newFunctionWithName_('stereo_sad')
    if function is None:
        raise SystemExit('compiled shader is missing stereo_sad')
    pipeline, error = device.newComputePipelineStateWithFunction_error_(
        function, None)
    if pipeline is None:
        raise SystemExit(f'could not create the stereo_sad pipeline: {error}')
    return pipeline


def allocate_buffer(metal: Any, device: Any, size: int) -> Any:
    buffer = device.newBufferWithLength_options_(
        size, metal.MTLResourceStorageModeShared)
    if buffer is None:
        raise SystemExit(f'could not allocate {size} bytes of Metal memory')
    return buffer


def upload_buffer(metal: Any, device: Any, value: np.ndarray) -> Any:
    array = np.ascontiguousarray(value)
    buffer = allocate_buffer(metal, device, array.nbytes)
    target = np.frombuffer(
        buffer.contents().as_buffer(array.nbytes), dtype=array.dtype)
    target[:] = array.reshape(-1)
    return buffer


def dispatch_sad(metal: Any, queue: Any, pipeline: Any, buffers: Sequence[Any],
                 groups: Any, threads: Any) -> Any:
    command = queue.commandBuffer()
    encoder = command.computeCommandEncoder()
    encoder.setComputePipelineState_(pipeline)
    for index, buffer in enumerate(buffers):
        encoder.setBuffer_offset_atIndex_(buffer, 0, index)
    encoder.dispatchThreadgroups_threadsPerThreadgroup_(groups, threads)
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    if command.error() is not None:
        raise RuntimeError(command.error())
    return command


def benchmark_pipeline(metal: Any, queue: Any, pipeline: Any,
                       buffers: Sequence[Any], groups: Any, threads: Any,
                       width: int, height: int,
                       repeats: int) -> SadBenchmarkStats:
    for _ in range(WARMUP_REPEATS):
        dispatch_sad(metal, queue, pipeline, buffers, groups, threads)
    gpu_times: list[float] = []
    wall_times: list[float] = []
    for _ in range(repeats):
        started = perf_counter()
        command = dispatch_sad(
            metal, queue, pipeline, buffers, groups, threads)
        wall_times.append(perf_counter() - started)
        gpu_times.append(command_gpu_seconds(command))
    output = np.frombuffer(
        buffers[2].contents().as_buffer(width * height * 4),
        dtype=np.float32).reshape(height, width).copy()
    gpu_seconds = (
        float(np.median(gpu_times)) if any(value > 0 for value in gpu_times)
        else None)
    return SadBenchmarkStats(gpu_seconds, float(np.median(wall_times)), output)


def benchmark_sad_case(metal: Any, device: Any, queue: Any,
                       reference_pipeline: Any, implementation_pipeline: Any,
                       frames: tuple[np.ndarray, np.ndarray],
                       width: int, height: int, num_disparities: int,
                       block_size: int,
                       repeats: int) -> tuple[SadBenchmarkStats,
                                              SadBenchmarkStats]:
    left, right = frames
    left_image = cv2.resize(
        left, (width, height), interpolation=cv2.INTER_LINEAR)
    right_image = cv2.resize(
        right, (width, height), interpolation=cv2.INTER_LINEAR)
    left_buffer = upload_buffer(metal, device, left_image)
    right_buffer = upload_buffer(metal, device, right_image)
    parameters = upload_buffer(metal, device, np.asarray(
        [width, height, 0, num_disparities, block_size // 2, 10],
        dtype=np.int32))
    groups = metal.MTLSizeMake((width + 15) // 16, (height + 15) // 16, 1)
    threads = metal.MTLSizeMake(16, 16, 1)
    reference_buffers = (
        left_buffer, right_buffer,
        allocate_buffer(metal, device, width * height * 4), parameters)
    implementation_buffers = (
        left_buffer, right_buffer,
        allocate_buffer(metal, device, width * height * 4), parameters)
    reference = benchmark_pipeline(
        metal, queue, reference_pipeline, reference_buffers, groups, threads,
        width, height, repeats)
    implementation = benchmark_pipeline(
        metal, queue, implementation_pipeline, implementation_buffers,
        groups, threads, width, height, repeats)
    return reference, implementation


def timed_seconds(stats: SadBenchmarkStats) -> float:
    if stats.gpu_seconds is not None:
        return stats.gpu_seconds
    return stats.wall_seconds


def positive_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f'expected an integer, got {value!r}') from exc
    if result <= 0:
        raise argparse.ArgumentTypeError('value must be positive')
    return result


def odd_int(value: str) -> int:
    result = positive_int(value)
    if result % 2 == 0:
        raise argparse.ArgumentTypeError('block size must be odd')
    return result


def size_argument(value: str) -> tuple[int, int]:
    try:
        width_text, height_text = value.lower().split('x', 1)
        width, height = int(width_text), int(height_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f'expected WIDTHxHEIGHT, got {value!r}') from exc
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError('size must be positive')
    return width, height


def markdown_header() -> str:
    cells = [
        'Frame', 'Disparities', 'Block', 'Reference (ms)',
        'Implementation (ms)', 'Speedup', 'Identical']
    return '| ' + ' | '.join(cells) + ' |'


def markdown_separator() -> str:
    return '|' + '|'.join(['---:'] * 7) + '|'


def markdown_row(width: int, height: int, num_disparities: int, block_size: int,
                 reference: SadBenchmarkStats,
                 implementation: SadBenchmarkStats) -> str:
    reference_seconds = timed_seconds(reference)
    implementation_seconds = timed_seconds(implementation)
    speedup = (reference_seconds / implementation_seconds
               if implementation_seconds > 0 else float('inf'))
    identical = 'yes' if np.array_equal(
        reference.output, implementation.output) else 'no'
    cells = [
        f'{width}x{height}', str(num_disparities), str(block_size),
        f'{reference_seconds * 1e3:.3f}',
        f'{implementation_seconds * 1e3:.3f}',
        f'{speedup:.2f}x', identical]
    return '| ' + ' | '.join(cells) + ' |'


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='Benchmark stereo_sad against a historical implementation')
    parser.add_argument(
        '--reference', default=REFERENCE_COMMIT,
        help='git revision for the baseline (default: %(default)s)')
    parser.add_argument(
        '--implementation', default=None,
        help='git revision for the implementation (default: working tree)')
    parser.add_argument(
        '--sizes', nargs='+', type=size_argument, default=list(DEFAULT_SIZES),
        metavar='WIDTHxHEIGHT',
        help='per-eye frame sizes (default: %(default)s)')
    parser.add_argument(
        '--blocks', nargs='+', type=odd_int, default=list(DEFAULT_BLOCK_SIZES),
        help='SAD block sizes (default: %(default)s)')
    parser.add_argument(
        '--disparities', nargs='+', type=positive_int,
        default=list(DEFAULT_DISPARITIES),
        help='disparity counts (default: %(default)s)')
    parser.add_argument(
        '--repeats', type=positive_int, default=DEFAULT_REPEATS,
        help='timed repetitions per case (default: %(default)s)')
    args = parser.parse_args(argv)

    reference_source = sad_shader(git_shader(args.reference))
    implementation_label = args.implementation or 'working tree'
    implementation_source = sad_shader(
        git_shader(args.implementation) if args.implementation
        else working_tree_shader())

    metal, device, queue = create_metal_context()
    reference_pipeline = compile_sad(device, reference_source)
    implementation_pipeline = compile_sad(device, implementation_source)
    try:
        frames = load_saved_frames()
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc

    print(f'Metal stereo_sad benchmark on {device.name()}')
    print(f'Reference: {args.reference}')
    print(f'Implementation: {implementation_label}')
    print()
    print(markdown_header())
    print(markdown_separator())

    mismatches = 0
    for width, height in args.sizes:
        for num_disparities in args.disparities:
            for block_size in args.blocks:
                reference, implementation = benchmark_sad_case(
                    metal, device, queue, reference_pipeline,
                    implementation_pipeline, frames, width, height,
                    num_disparities, block_size, args.repeats)
                if not np.array_equal(
                        reference.output, implementation.output):
                    mismatches += 1
                print(
                    markdown_row(
                        width, height, num_disparities, block_size,
                        reference, implementation),
                    flush=True)

    print()
    print(
        'Times are median GPU kernel durations from command-buffer '
        f'timestamps over {args.repeats} runs after {WARMUP_REPEATS} '
        'warmup runs; wall time is used only when timestamps are '
        'unavailable.')
    return 1 if mismatches else 0


if __name__ == '__main__':
    sys.exit(main())
