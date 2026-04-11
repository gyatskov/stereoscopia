from __future__ import annotations

import ctypes
import importlib
import mmap
import sys
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from ..contracts import (BackendCapabilities, Buffer, BufferLayout,
                         BufferRole, CapturedFrame, DenoiseOptions,
                         DisparityFrame, DisparityOptions, FrameGeometry,
                         HostArray, LayoutKind, MedianBlurOptions,
                         MetricDepthFrame, MorphCloseOptions, OptionCapability,
                         PipelinePlan, PointCloudFrame, RoiOptions, StageKind,
                         StereoGeometry, StereoPair, TemporalOptions)
from .base import BackendUnavailable


def _load_mlock_library() -> Any:
    if not sys.platform.startswith('darwin'):
        return None
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mlock.restype = ctypes.c_int
        libc.munlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.munlock.restype = ctypes.c_int
    except (AttributeError, OSError):
        return None
    return libc


_mlock_library = _load_mlock_library()
_PAGE_SIZE = mmap.PAGESIZE
_CAPTURE_LAYOUTS = frozenset({'yuyv', 'mono', 'bgr'})
_STAGES = frozenset(StageKind)


@dataclass(frozen=True)
class MetalImage:
    buffer: Any
    width: int
    height: int
    channels: int
    dtype: Any
    eye_offset: int = 0
    owner: Any = None

    @property
    def shape(self) -> tuple[int, ...]:
        if self.channels == 1:
            return self.height, self.width
        return self.height, self.width, self.channels

_SHADER = r'''
using namespace metal;

struct Parameters {
    int width;
    int height;
    int min_disparity;
    int num_disparities;
    int radius;
    int uniqueness_ratio;
};

kernel void stereo_sad(
    const device uchar* left [[buffer(0)]],
    const device uchar* right [[buffer(1)]],
    device float* disparity [[buffer(2)]],
    constant Parameters& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
    constexpr int TILE = 16;
    constexpr int MAX_RADIUS = 15;
    constexpr int DISPARITY_CHUNK = 64;
    constexpr int LEFT_COLS = TILE + 2 * MAX_RADIUS;
    constexpr int RIGHT_COLS = TILE + DISPARITY_CHUNK + 2 * MAX_RADIUS;
    constexpr int SHARED_ROWS = TILE + 2 * MAX_RADIUS;

    threadgroup uchar shared_left[SHARED_ROWS * LEFT_COLS];
    threadgroup uchar shared_right[SHARED_ROWS * RIGHT_COLS];

    const int x = int(gid.x);
    const int y = int(gid.y);
    const int radius = p.radius;
    const int group_x = int(tgid.x) * TILE;
    const int group_y = int(tgid.y) * TILE;
    const int lane = int(tid.y) * TILE + int(tid.x);
    const bool active = x < p.width && y < p.height;
    const bool valid = active && x >= radius && x < p.width - radius &&
                       y >= radius && y < p.height - radius;

    const int rows = TILE + 2 * radius;
    const int left_cols = TILE + 2 * radius;
    const int left_count = rows * left_cols;
    for (int i = lane; i < left_count; i += TILE * TILE) {
        const int row = i / left_cols;
        const int col = i - row * left_cols;
        const int gy = group_y - radius + row;
        const int gx = group_x - radius + col;
        uchar value = 0;
        if (gx >= 0 && gx < p.width && gy >= 0 && gy < p.height) {
            value = left[gy * p.width + gx];
        }
        shared_left[row * LEFT_COLS + col] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float best_cost = INFINITY;
    float second_cost = INFINITY;
    int best_disparity = 0;
    const int first_disparity = p.min_disparity;
    const int end_disparity = p.min_disparity + p.num_disparities;

    for (int chunk_start = first_disparity; chunk_start < end_disparity;
         chunk_start += DISPARITY_CHUNK) {
        const int chunk_end = min(chunk_start + DISPARITY_CHUNK, end_disparity);
        const int chunk_last = chunk_end - 1;
        const int right_origin = group_x - chunk_last - radius;
        const int right_cols = TILE + (chunk_last - chunk_start) + 2 * radius;
        const int right_count = rows * right_cols;
        for (int i = lane; i < right_count; i += TILE * TILE) {
            const int row = i / right_cols;
            const int col = i - row * right_cols;
            const int gy = group_y - radius + row;
            const int gx = right_origin + col;
            uchar value = 0;
            if (gx >= 0 && gx < p.width && gy >= 0 && gy < p.height) {
                value = right[gy * p.width + gx];
            }
            shared_right[row * RIGHT_COLS + col] = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            for (int d = chunk_start; d < chunk_end; ++d) {
                const int right_x = x - d;
                if (right_x < radius || right_x >= p.width - radius) continue;

                const int left_offset = int(tid.x) + radius;
                const int right_offset = int(tid.x) + (chunk_last - d) + radius;
                float cost = 0.0f;
                for (int oy = -radius; oy <= radius; ++oy) {
                    const int row = (int(tid.y) + oy + radius);
                    const int left_row = row * LEFT_COLS;
                    const int right_row = row * RIGHT_COLS;
                    for (int ox = -radius; ox <= radius; ++ox) {
                        const int left_value = int(
                            shared_left[left_row + left_offset + ox]);
                        const int right_value = int(
                            shared_right[right_row + right_offset + ox]);
                        cost += float(metal::abs(left_value - right_value));
                    }
                }
                if (cost < best_cost) {
                    second_cost = best_cost;
                    best_cost = cost;
                    best_disparity = d;
                } else if (cost < second_cost) {
                    second_cost = cost;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        const bool unique = p.uniqueness_ratio <= 0 ||
            (second_cost - best_cost) * 100.0f >
            best_cost * float(p.uniqueness_ratio);
        disparity[y * p.width + x] =
            valid && metal::isfinite(best_cost) && unique ?
            float(best_disparity) : 0.0f;
    }
}

kernel void dog_luma(
    const device uchar* input [[buffer(0)]],
    device uchar* output [[buffer(1)]],
    constant int2& size [[buffer(2)]],
    constant float& gain [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    const int width = size.x;
    const int height = size.y;
    const int x = int(gid.x);
    const int y = int(gid.y);
    if (x >= width || y >= height) {
        return;
    }
    const float small[5] = {
        0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
    const float large[9] = {
        0.081675f, 0.101645f, 0.118836f, 0.130504f, 0.134658f,
        0.130504f, 0.118836f, 0.101645f, 0.081675f};
    float near = 0.0f;
    float far = 0.0f;
    for (int dy = -2; dy <= 2; ++dy) {
        const int sy = metal::clamp(y + dy, 0, height - 1);
        for (int dx = -2; dx <= 2; ++dx) {
            const int sx = metal::clamp(x + dx, 0, width - 1);
            near += float(input[sy * width + sx]) *
                    small[dy + 2] * small[dx + 2];
        }
    }
    for (int dy = -4; dy <= 4; ++dy) {
        const int sy = metal::clamp(y + dy, 0, height - 1);
        for (int dx = -4; dx <= 4; ++dx) {
            const int sx = metal::clamp(x + dx, 0, width - 1);
            far += float(input[sy * width + sx]) *
                   large[dy + 4] * large[dx + 4];
        }
    }
    const float value = 128.0f + gain * (near - far);
    output[y * width + x] = uchar(metal::clamp(value, 0.0f, 255.0f));
}

struct RectifyParameters {
    int input_width;
    int input_height;
    int channels;
    int view_width;
    int view_height;
    int eye_offset;
};

kernel void rectify_luma(
    const device metal::uchar* source [[buffer(0)]],
    const device float* map_x [[buffer(1)]],
    const device float* map_y [[buffer(2)]],
    device metal::uchar* output [[buffer(3)]],
    constant RectifyParameters& p [[buffer(4)]],
    metal::uint2 gid [[thread_position_in_grid]]) {
    const int x = int(gid.x);
    const int y = int(gid.y);
    if (x >= p.view_width || y >= p.view_height) return;
    const int index = y * p.view_width + x;
    const float sx = map_x[index] + float(p.eye_offset);
    const float sy = map_y[index];
    if (sx < 0.0f || sy < 0.0f || sx >= float(p.input_width - 1) ||
        sy >= float(p.input_height - 1)) {
        output[index] = 0;
        return;
    }
    const int x0 = int(floor(sx));
    const int y0 = int(floor(sy));
    const float fx = sx - float(x0);
    const float fy = sy - float(y0);
    const int stride = p.input_width * p.channels;
    const int i00 = y0 * stride + x0 * p.channels;
    const int i10 = i00 + p.channels;
    const int i01 = i00 + stride;
    const int i11 = i01 + p.channels;
    float a, b, c, d;
    if (p.channels == 3) {
        a = float(source[i00]) * 0.114f + float(source[i00 + 1]) * 0.587f +
            float(source[i00 + 2]) * 0.299f;
        b = float(source[i10]) * 0.114f + float(source[i10 + 1]) * 0.587f +
            float(source[i10 + 2]) * 0.299f;
        c = float(source[i01]) * 0.114f + float(source[i01 + 1]) * 0.587f +
            float(source[i01 + 2]) * 0.299f;
        d = float(source[i11]) * 0.114f + float(source[i11 + 1]) * 0.587f +
            float(source[i11 + 2]) * 0.299f;
    } else {
        a = float(source[i00]);
        b = float(source[i10]);
        c = float(source[i01]);
        d = float(source[i11]);
    }
    const float top = a + fx * (b - a);
    const float bottom = c + fx * (d - c);
    output[index] = metal::uchar(clamp(top + fy * (bottom - top), 0.0f, 255.0f));
}

kernel void rectify_rgb(
    const device metal::uchar* source [[buffer(0)]],
    const device float* map_x [[buffer(1)]],
    const device float* map_y [[buffer(2)]],
    device metal::uchar* output [[buffer(3)]],
    constant RectifyParameters& p [[buffer(4)]],
    metal::uint2 gid [[thread_position_in_grid]]) {
    const int x = int(gid.x), y = int(gid.y);
    if (x >= p.view_width || y >= p.view_height) return;
    const int pixel = y * p.view_width + x;
    const float sx = map_x[pixel] + float(p.eye_offset);
    const float sy = map_y[pixel];
    if (sx < 0.0f || sy < 0.0f || sx >= float(p.input_width - 1) ||
        sy >= float(p.input_height - 1)) {
        output[pixel * 3 + 0] = 0;
        output[pixel * 3 + 1] = 0;
        output[pixel * 3 + 2] = 0;
        return;
    }
    const int x0 = int(floor(sx)), y0 = int(floor(sy));
    const float fx = sx - float(x0), fy = sy - float(y0);
    const int stride = p.input_width * 3;
    const int i00 = y0 * stride + x0 * 3;
    const int i10 = i00 + 3, i01 = i00 + stride, i11 = i01 + 3;
    for (int channel = 0; channel < 3; ++channel) {
        int source_channel = 2 - channel;
        const float a = float(source[i00 + source_channel]);
        const float b = float(source[i10 + source_channel]);
        const float c = float(source[i01 + source_channel]);
        const float d = float(source[i11 + source_channel]);
        const float top = a + fx * (b - a);
        const float bottom = c + fx * (d - c);
        output[pixel * 3 + channel] = metal::uchar(
            clamp(top + fy * (bottom - top), 0.0f, 255.0f));
    }
}

kernel void rgb_to_luma(
    const device metal::uchar* source [[buffer(0)]],
    device metal::uchar* output [[buffer(1)]],
    constant int& count [[buffer(2)]],
    metal::uint gid [[thread_position_in_grid]]) {
    if (gid >= uint(count)) return;
    int index = int(gid) * 3;
    output[gid] = metal::uchar(
        float(source[index + 0]) * 0.299f +
        float(source[index + 1]) * 0.587f +
        float(source[index + 2]) * 0.114f
    );
}

struct CaptureLumaParameters {
    int width;
    int height;
    int mode;
};

kernel void capture_luma(
    const device metal::uchar* source [[buffer(0)]],
    device metal::uchar* output [[buffer(1)]],
    constant CaptureLumaParameters& p [[buffer(2)]],
    metal::uint2 gid [[thread_position_in_grid]]) {
    const int x = int(gid.x);
    const int y = int(gid.y);
    if (x >= p.width || y >= p.height) return;
    const int index = y * p.width + x;
    if (p.mode == 0) {
        output[index] = source[index * 2];
    } else {
        const int base = index * 3;
        const uint value = uint(source[base]) * 1868u +
                           uint(source[base + 1]) * 9617u +
                           uint(source[base + 2]) * 4899u + 8192u;
        output[index] = metal::uchar(value >> 14);
    }
}

kernel void reproject_points(
    const device float* disparity [[buffer(0)]],
    const device float* q [[buffer(1)]],
    device float4* points [[buffer(2)]],
    constant int& width [[buffer(3)]],
    constant int& height [[buffer(4)]],
    metal::uint2 gid [[thread_position_in_grid]]) {
    const int x = int(gid.x);
    const int y = int(gid.y);
    if (x >= width || y >= height) return;
    const int index = y * width + x;
    const float4 v = float4(float(x), float(y), disparity[index], 1.0f);
    const float4 out = float4(
        dot(float4(q[0], q[1], q[2], q[3]), v),
        dot(float4(q[4], q[5], q[6], q[7]), v),
        dot(float4(q[8], q[9], q[10], q[11]), v),
        dot(float4(q[12], q[13], q[14], q[15]), v)
    );
    points[index] = float4(out.xyz / out.w, 1.0f);
}

kernel void metric_depth(
    const device float* disparity [[buffer(0)]],
    const device metal::uchar* input_validity [[buffer(1)]],
    device float* depth [[buffer(2)]],
    device metal::uchar* output_validity [[buffer(3)]],
    const device float* q [[buffer(4)]],
    constant int& has_validity [[buffer(5)]],
    constant int2& size [[buffer(6)]],
    metal::uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint(size.x) || gid.y >= uint(size.y)) return;
    const int index = int(gid.y) * size.x + int(gid.x);
    const float value = disparity[index];
    const float x = float(gid.x);
    const float y = float(gid.y);
    const float numerator = q[8] * x + q[9] * y + q[10] * value + q[11];
    const float denominator = q[12] * x + q[13] * y + q[14] * value + q[15];
    const float result = numerator / denominator;
    bool valid = isfinite(value) && value > 0.0f &&
                 isfinite(result) && result > 0.0f;
    if (has_validity != 0 && input_validity[index] == 0) valid = false;
    depth[index] = valid ? result : 0.0f;
    output_validity[index] = valid ? 1 : 0;
}

kernel void image_to_rgb(
    const device metal::uchar* source [[buffer(0)]],
    device metal::uchar* output [[buffer(1)]],
    constant int& pixel_count [[buffer(2)]],
    metal::uint gid [[thread_position_in_grid]]) {
    if (gid >= uint(pixel_count)) return;
    metal::uchar value = source[gid];
    output[gid * 3] = value;
    output[gid * 3 + 1] = value;
    output[gid * 3 + 2] = value;
}

kernel void visualize_luma(
    const device metal::uchar* source [[buffer(0)]],
    device metal::uchar* output [[buffer(1)]],
    constant int& mode [[buffer(2)]],
    constant int2& size [[buffer(3)]],
    metal::uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint(size.x) || gid.y >= uint(size.y)) return;
    const int index = int(gid.y) * size.x + int(gid.x);
    const float t = float(source[index]) / 255.0f;
    const float3 color = mode == 0 ? float3(t) : float3(
        clamp(1.5f - abs(4.0f * t - 3.0f), 0.0f, 1.0f),
        clamp(1.5f - abs(4.0f * t - 2.0f), 0.0f, 1.0f),
        clamp(1.5f - abs(4.0f * t - 1.0f), 0.0f, 1.0f)
    );
    output[index * 3] = metal::uchar(color.r * 255.0f);
    output[index * 3 + 1] = metal::uchar(color.g * 255.0f);
    output[index * 3 + 2] = metal::uchar(color.b * 255.0f);
}

struct CropParameters {
    int width;
    int height;
    int channels;
    int bytes_per_channel;
    int top;
    int left;
    int output_width;
    int output_height;
};

struct VisualParameters {
    float low;
    float scale;
    float max_depth;
    int mode;
    int depth;
};

struct FilterParameters {
    int width;
    int height;
    int window;
    int mode;
    int channels;
    float h;
    float spatial_sigma;
};

kernel void filter_u8(
    const device metal::uchar* source [[buffer(0)]],
    device metal::uchar* output [[buffer(1)]],
    constant FilterParameters& p [[buffer(2)]],
    metal::uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint(p.width) || gid.y >= uint(p.height)) return;
    const int radius = p.window / 2;
    const int x = int(gid.x), y = int(gid.y);
    for (int channel = 0; channel < p.channels; ++channel) {
        const int index = (y * p.width + x) * p.channels + channel;
        if (p.mode == 0) {
            float values[225];
            int count = 0;
            for (int oy = -radius; oy <= radius; ++oy)
                for (int ox = -radius; ox <= radius; ++ox) {
                    int px = clamp(x + ox, 0, p.width - 1);
                    int py = clamp(y + oy, 0, p.height - 1);
                    values[count++] = float(source[(py * p.width + px) * p.channels + channel]);
                }
            for (int i = 1; i < count; ++i) {
                float value = values[i];
                int j = i - 1;
                while (j >= 0 && values[j] > value) {
                    values[j + 1] = values[j];
                    --j;
                }
                values[j + 1] = value;
            }
            output[index] = metal::uchar(values[count / 2]);
        } else {
            const float center = float(source[index]);
            float sum = 0.0f, weight_sum = 0.0f;
            for (int oy = -radius; oy <= radius; ++oy)
                for (int ox = -radius; ox <= radius; ++ox) {
                    const int px = clamp(x + ox, 0, p.width - 1);
                    const int py = clamp(y + oy, 0, p.height - 1);
                    const float sample = float(source[(py * p.width + px) * p.channels + channel]);
                    const float color = (sample - center) / max(p.h, 1e-6f);
                    const float spatial = float(ox * ox + oy * oy) /
                                    max(p.spatial_sigma * p.spatial_sigma, 1.0f);
                    float weight = exp(-0.5f * (color * color + spatial));
                    sum += sample * weight;
                    weight_sum += weight;
                }
            output[index] = metal::uchar(clamp(sum / weight_sum, 0.0f, 255.0f));
        }
    }
}

kernel void filter_f32(
    const device float* source [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant FilterParameters& p [[buffer(2)]],
    metal::uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint(p.width) || gid.y >= uint(p.height)) return;
    int radius = p.window / 2;
    int x = int(gid.x), y = int(gid.y);
    for (int channel = 0; channel < p.channels; ++channel) {
    int index = (y * p.width + x) * p.channels + channel;
    if (p.mode == 0) {
        float values[225];
        int count = 0;
        for (int oy = -radius; oy <= radius; ++oy)
            for (int ox = -radius; ox <= radius; ++ox) {
                int px = clamp(x + ox, 0, p.width - 1);
                int py = clamp(y + oy, 0, p.height - 1);
                values[count++] = source[(py * p.width + px) * p.channels + channel];
            }
        for (int i = 1; i < count; ++i) {
            float value = values[i];
            int j = i - 1;
            while (j >= 0 && values[j] > value) {
                values[j + 1] = values[j];
                --j;
            }
            values[j + 1] = value;
        }
        output[index] = values[count / 2];
    } else if (p.mode == 1) {
        const float center = source[index];
        float sum = 0.0f, weight_sum = 0.0f;
        for (int oy = -radius; oy <= radius; ++oy)
            for (int ox = -radius; ox <= radius; ++ox) {
                int px = clamp(x + ox, 0, p.width - 1);
                int py = clamp(y + oy, 0, p.height - 1);
                float sample = source[(py * p.width + px) * p.channels + channel];
                float color = (sample - center) / max(p.h, 1e-6f);
                float spatial = float(ox * ox + oy * oy) /
                                max(p.spatial_sigma * p.spatial_sigma, 1.0f);
                float weight = exp(-0.5f * (color * color + spatial));
                sum += sample * weight;
                weight_sum += weight;
            }
        output[index] = sum / weight_sum;
    } else {
        float result = p.mode == 2 ? -INFINITY : INFINITY;
        const int anchor = p.window / 2;
        for (int ky = 0; ky < p.window; ++ky) {
            const int dy = ky - anchor;
            if (dy < -radius || dy > radius) continue;
            const int dx = radius == 0 ? 0 : int(round(
                float(radius) * sqrt(
                    float(radius * radius - dy * dy) /
                    float(radius * radius))));
            const int start = max(anchor - dx, 0);
            const int stop = min(anchor + dx + 1, p.window);
            for (int kx = start; kx < stop; ++kx) {
                int px = clamp(x + kx - anchor, 0, p.width - 1);
                int py = clamp(y + dy, 0, p.height - 1);
                float sample = source[(py * p.width + px) * p.channels + channel];
                result = p.mode == 2 ? max(result, sample) : min(result, sample);
            }
        }
        output[index] = result;
    }
    }
}

struct ResizeParameters {
    int input_width;
    int input_height;
    int output_width;
    int output_height;
    int channels;
};

kernel void resize_u8(
    const device metal::uchar* source [[buffer(0)]],
    device metal::uchar* output [[buffer(1)]],
    constant ResizeParameters& p [[buffer(2)]],
    metal::uint2 gid [[thread_position_in_grid]]) {
    int out_width = p.output_width, out_height = p.output_height;
    if (gid.x >= uint(out_width) || gid.y >= uint(out_height)) return;
    const float sx = (float(gid.x) + 0.5f) * float(p.input_width) / float(out_width) - 0.5f;
    const float sy = (float(gid.y) + 0.5f) * float(p.input_height) / float(out_height) - 0.5f;
    const int x0 = clamp(int(floor(sx)), 0, p.input_width - 1);
    const int y0 = clamp(int(floor(sy)), 0, p.input_height - 1);
    const int x1 = min(x0 + 1, p.input_width - 1);
    const int y1 = min(y0 + 1, p.input_height - 1);
    const float fx = clamp(sx - floor(sx), 0.0f, 1.0f);
    const float fy = clamp(sy - floor(sy), 0.0f, 1.0f);
    for (int channel = 0; channel < p.channels; ++channel) {
        const float a = float(source[(y0 * p.input_width + x0) * p.channels + channel]);
        const float b = float(source[(y0 * p.input_width + x1) * p.channels + channel]);
        const float c = float(source[(y1 * p.input_width + x0) * p.channels + channel]);
        const float d = float(source[(y1 * p.input_width + x1) * p.channels + channel]);
        output[(int(gid.y) * out_width + int(gid.x)) * p.channels + channel] =
            metal::uchar(mix(mix(a, b, fx), mix(c, d, fx), fy));
    }
}

kernel void resize_f32(
    const device float* source [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant ResizeParameters& p [[buffer(2)]],
    metal::uint2 gid [[thread_position_in_grid]]) {
    int out_width = p.output_width, out_height = p.output_height;
    if (gid.x >= uint(out_width) || gid.y >= uint(out_height)) return;
    const float sx = (float(gid.x) + 0.5f) * float(p.input_width) / float(out_width) - 0.5f;
    const float sy = (float(gid.y) + 0.5f) * float(p.input_height) / float(out_height) - 0.5f;
    const int x0 = clamp(int(floor(sx)), 0, p.input_width - 1);
    const int y0 = clamp(int(floor(sy)), 0, p.input_height - 1);
    const int x1 = min(x0 + 1, p.input_width - 1);
    const int y1 = min(y0 + 1, p.input_height - 1);
    const float fx = clamp(sx - floor(sx), 0.0f, 1.0f);
    const float fy = clamp(sy - floor(sy), 0.0f, 1.0f);
    const float a = source[y0 * p.input_width + x0];
    const float b = source[y0 * p.input_width + x1];
    const float c = source[y1 * p.input_width + x0];
    const float d = source[y1 * p.input_width + x1];
    output[int(gid.y) * out_width + int(gid.x)] =
        mix(mix(a, b, fx), mix(c, d, fx), fy);
}

kernel void temporal_ema(
    const device float* current [[buffer(0)]],
    const device float* previous [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant float& alpha [[buffer(3)]],
    constant int2& size [[buffer(4)]],
    metal::uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint(size.x) || gid.y >= uint(size.y)) return;
    const int index = int(gid.y) * size.x + int(gid.x);
    const float value = current[index];
    const float prior = previous[index];
    output[index] = (!isfinite(value) || value <= 0.0f) ? prior :
        alpha * value + (1.0f - alpha) * prior;
}

struct TemporalParameters {
    int width;
    int height;
    int history_count;
};

kernel void temporal_median(
    const device float* current [[buffer(0)]],
    const device float* history [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant TemporalParameters& p [[buffer(3)]],
    metal::uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint(p.width) || gid.y >= uint(p.height)) return;
    const int index = int(gid.y) * p.width + int(gid.x);
    float values[15];
    int count = 0;
    float value = current[index];
    if (value > 0.0f && isfinite(value)) values[count++] = value;
    int pixel_count = p.width * p.height;
    for (int frame = 0; frame < p.history_count; ++frame) {
        value = history[frame * pixel_count + index];
        if (value > 0.0f && isfinite(value)) values[count++] = value;
    }
    for (int i = 1; i < count; ++i) {
        value = values[i];
        int j = i - 1;
        while (j >= 0 && values[j] > value) {
            values[j + 1] = values[j];
            --j;
        }
        values[j + 1] = value;
    }
    if (count == 0) {
        output[index] = 0.0f;
    } else if (count % 2 == 1) {
        output[index] = values[count / 2];
    } else {
        output[index] = 0.5f * (values[count / 2 - 1] + values[count / 2]);
    }
}

// Scalar Multiplication of buffer with constant
kernel void scale_f32(
    const device float* source [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant float& scale [[buffer(2)]],
    constant int& count [[buffer(3)]],
    metal::uint gid [[thread_position_in_grid]]) {
    if (gid < uint(count)) output[gid] = source[gid] * scale;
}

kernel void validity_f32(
    const device float* source [[buffer(0)]],
    device metal::uchar* output [[buffer(1)]],
    constant int& count [[buffer(2)]],
    metal::uint gid [[thread_position_in_grid]]) {
    if (gid >= uint(count)) return;
    const float value = source[gid];
    output[gid] = (isfinite(value) && value > 0.0f) ? 1 : 0;
}

kernel void flip_horizontal(
    const device metal::uchar* source [[buffer(0)]],
    device metal::uchar* output [[buffer(1)]],
    constant int& width [[buffer(2)]],
    constant int& height [[buffer(3)]],
    constant int& pixel_stride [[buffer(4)]],
    metal::uint2 gid [[thread_position_in_grid]]) {
    const int x = int(gid.x);
    const int y = int(gid.y);
    if (x >= width || y >= height) return;
    const int sx = width - 1 - x;
    const int base = y * width + x;
    const int sbase = y * width + sx;
    for (int b = 0; b < pixel_stride; ++b) {
        output[base * pixel_stride + b] = source[sbase * pixel_stride + b];
    }
}

kernel void lr_consistency(
    const device float* disparity [[buffer(0)]],
    const device float* reverse_disparity [[buffer(1)]],
    device metal::uchar* output [[buffer(2)]],
    constant int& width [[buffer(3)]],
    constant int& height [[buffer(4)]],
    constant float& tolerance [[buffer(5)]],
    metal::uint2 gid [[thread_position_in_grid]]) {
    const int x = int(gid.x);
    const int y = int(gid.y);
    if (x >= width || y >= height) return;
    const int index = y * width + x;
    const float d = disparity[index];
    bool ok = metal::isfinite(d) && d > 0.0f;
    if (ok) {
        const int sample_x = x - int(metal::round(d));
        if (sample_x >= 0 && sample_x < width) {
            const int sample_index = y * width + sample_x;
            const float rd = reverse_disparity[sample_index];
            ok = metal::isfinite(rd) && rd > 0.0f &&
                 metal::fabs(rd - d) <= tolerance;
        } else {
            ok = false;
        }
    }
    output[index] = ok ? 1 : 0;
}

kernel void apply_validity(
    const device float* source [[buffer(0)]],
    const device metal::uchar* validity [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant int& count [[buffer(3)]],
    metal::uint gid [[thread_position_in_grid]]) {
    if (gid >= uint(count)) return;
    output[gid] = validity[gid] != 0 ? source[gid] : 0.0f;
}

kernel void point_validity(
    const device float4* source [[buffer(0)]],
    const device float* disparity [[buffer(1)]],
    const device metal::uchar* input_validity [[buffer(2)]],
    device metal::uchar* output [[buffer(3)]],
    constant int& has_validity [[buffer(4)]],
    constant int& count [[buffer(5)]],
    metal::uint gid [[thread_position_in_grid]]) {
    if (gid >= uint(count)) return;
    const float4 value = source[gid];
    const float d = disparity[gid];
    bool valid = isfinite(value.x) && isfinite(value.y) &&
                 isfinite(value.z) && isfinite(d) && d > 0.0f;
    if (has_validity != 0 && input_validity[gid] == 0) valid = false;
    output[gid] = valid ? 1 : 0;
}

kernel void filter_points(
    const device float4* points [[buffer(0)]],
    const device metal::uchar* input_validity [[buffer(1)]],
    device metal::uchar* output [[buffer(2)]],
    constant float* bounds [[buffer(3)]],
    constant int& has_validity [[buffer(4)]],
    constant int& count [[buffer(5)]],
    metal::uint gid [[thread_position_in_grid]]) {
    if (gid >= uint(count)) return;
    const float4 value = points[gid];
    bool valid = isfinite(value.x) && isfinite(value.y) &&
                 isfinite(value.z);
    if (valid) {
        valid = value.x >= bounds[0] && value.y >= bounds[1] &&
                value.z >= bounds[2] && value.x <= bounds[3] &&
                value.y <= bounds[4] && value.z <= bounds[5];
    }
    if (has_validity != 0 && input_validity[gid] == 0) valid = false;
    output[gid] = valid ? 1 : 0;
}

kernel void crop_bytes(
    const device metal::uchar* source [[buffer(0)]],
    device metal::uchar* output [[buffer(1)]],
    constant CropParameters& p [[buffer(2)]],
    metal::uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint(p.output_width) || gid.y >= uint(p.output_height)) return;
    int element_size = p.channels * p.bytes_per_channel;
    int src = ((int(gid.y) + p.top) * p.width + int(gid.x) + p.left) * element_size;
    int dst = (int(gid.y) * p.output_width + int(gid.x)) * element_size;
    for (int byte = 0; byte < element_size; ++byte) output[dst + byte] = source[src + byte];
}

kernel void visualize_scalar(
    const device float* source [[buffer(0)]],
    device metal::uchar* output [[buffer(1)]],
    constant VisualParameters& p [[buffer(2)]],
    constant int2& size [[buffer(3)]],
    metal::uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint(size.x) || gid.y >= uint(size.y)) return;
    const int index = int(gid.y) * size.x + int(gid.x);
    const float value = source[index];
    bool valid = metal::isfinite(value) && value > 0.0f;
    float normalized = 0.0f;
    if (p.depth != 0) {
        valid = valid && value <= p.max_depth;
        normalized = clamp(255.0f - value / p.max_depth * 255.0f,
                           0.0f, 255.0f);
    } else {
        normalized = clamp((value - p.low) / max(p.scale, 1e-12f) * 255.0f,
                           0.0f, 255.0f);
    }
    const float t = normalized / 255.0f;
    const bool grayscale = p.mode == 0;
    const float3 color = grayscale ? float3(t) : float3(
        clamp(1.5f - abs(4.0f * t - 3.0f), 0.0f, 1.0f),
        clamp(1.5f - abs(4.0f * t - 2.0f), 0.0f, 1.0f),
        clamp(1.5f - abs(4.0f * t - 1.0f), 0.0f, 1.0f));
    const int out_index = index * 3;
    output[out_index] = valid ? metal::uchar(color.r * 255.0f) : 0;
    output[out_index + 1] = valid ? metal::uchar(color.g * 255.0f) : 0;
    output[out_index + 2] = valid ? metal::uchar(color.b * 255.0f) : 0;
}

kernel void visualize_depth_color(
    const device float* source [[buffer(0)]],
    const device metal::uchar* color [[buffer(1)]],
    device metal::uchar* output [[buffer(2)]],
    constant VisualParameters& p [[buffer(3)]],
    constant int2& size [[buffer(4)]],
    metal::uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint(size.x) || gid.y >= uint(size.y)) return;
    const int index = int(gid.y) * size.x + int(gid.x);
    const float value = source[index];
    const bool valid = metal::isfinite(value) && value > 0.0f &&
                       value <= p.max_depth;
    const float alpha = valid
        ? clamp(1.0f - value / p.max_depth, 0.0f, 1.0f) : 0.0f;
    const int color_index = index * 3;
    output[color_index] = valid
        ? metal::uchar(float(color[color_index]) * alpha) : 0;
    output[color_index + 1] = valid
        ? metal::uchar(float(color[color_index + 1]) * alpha) : 0;
    output[color_index + 2] = valid
        ? metal::uchar(float(color[color_index + 2]) * alpha) : 0;
}

kernel void visualize_disparity_color(
    const device float* source [[buffer(0)]],
    const device metal::uchar* color [[buffer(1)]],
    device metal::uchar* output [[buffer(2)]],
    constant VisualParameters& p [[buffer(3)]],
    constant int2& size [[buffer(4)]],
    metal::uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint(size.x) || gid.y >= uint(size.y)) return;
    const int index = int(gid.y) * size.x + int(gid.x);
    const float value = source[index];
    const bool valid = metal::isfinite(value) && value > 0.0f;
    const float alpha = valid
        ? clamp((value - p.low) / max(p.scale, 1e-12f), 0.0f, 1.0f)
        : 0.0f;
    const int color_index = index * 3;
    output[color_index] = valid
        ? metal::uchar(float(color[color_index]) * alpha) : 0;
    output[color_index + 1] = valid
        ? metal::uchar(float(color[color_index + 1]) * alpha) : 0;
    output[color_index + 2] = valid
        ? metal::uchar(float(color[color_index + 2]) * alpha) : 0;
}

struct CloudParameters {
    int width;
    int height;
    int stride;
    int radius;
    int roi_count;
    int source_channels;
    float max_depth;
    float fov;
    float yaw;
    float pitch;
    float distance;
};

struct CloudClearParameters {
    int count;
    int red;
    int green;
    int blue;
};

kernel void clear_cloud(
    device metal::uchar* image [[buffer(0)]],
    device atomic_uint* z_buffer [[buffer(1)]],
    constant CloudClearParameters& p [[buffer(2)]],
    metal::uint gid [[thread_position_in_grid]]) {
    if (gid >= uint(p.count)) return;
    image[gid * 3] = metal::uchar(p.red);
    image[gid * 3 + 1] = metal::uchar(p.green);
    image[gid * 3 + 2] = metal::uchar(p.blue);
    atomic_store_explicit(&z_buffer[gid], 0x7f800000u, memory_order_relaxed);
}

float3 rotate_cloud(float3 point, constant CloudParameters& p) {
    const float cy = cos(p.yaw), sy = sin(p.yaw);
    const float cp = cos(p.pitch), sp = sin(p.pitch);
    const float x = cy * point.x + sy * point.z;
    const float z = -sy * point.x + cy * point.z;
    return float3(x, cp * point.y - sp * z,
                  sp * point.y + cp * z + p.distance);
}

bool cloud_point_valid(float3 point, const device float* bounds,
                       constant CloudParameters& p) {
    if (!all(isfinite(point)) || point.z <= 0.0f) return false;
    if (p.max_depth > 0.0f && point.z >= p.max_depth) return false;
    for (int i = 0; i < p.roi_count; ++i) {
        const device float* bound = bounds + i * 6;
        if (any(point < float3(bound[0], bound[1], bound[2])) ||
            any(point > float3(bound[3], bound[4], bound[5]))) return false;
    }
    return true;
}

kernel void project_cloud(
    const device float4* points [[buffer(0)]],
    const device float* bounds [[buffer(1)]],
    device atomic_uint* z_buffer [[buffer(2)]],
    constant CloudParameters& p [[buffer(3)]],
    metal::uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint(p.width) || gid.y >= uint(p.height) ||
        int(gid.x) % p.stride != 0 || int(gid.y) % p.stride != 0) return;
    const int index = int(gid.y) * p.width + int(gid.x);
    const float3 point = points[index].xyz;
    if (!cloud_point_valid(point, bounds, p)) return;
    const float3 camera = rotate_cloud(point, p);
    if (camera.z <= 0.05f) return;
    float focal = 0.5f * float(p.width) / tan(p.fov * 0.5f);
    const int u = int(round(0.5f * float(p.width) + focal * camera.x / camera.z));
    const int v = int(round(0.5f * float(p.height) + focal * camera.y / camera.z));
    const uint depth = as_type<uint>(camera.z);
    for (int oy = -p.radius; oy <= p.radius; ++oy)
        for (int ox = -p.radius; ox <= p.radius; ++ox) {
            const int x = u + ox, y = v + oy;
            if (x < 0 || x >= p.width || y < 0 || y >= p.height) continue;
            atomic_fetch_min_explicit(
                &z_buffer[y * p.width + x], depth, memory_order_relaxed);
        }
}

kernel void draw_cloud(
    const device float4* points [[buffer(0)]],
    const device metal::uchar* source [[buffer(1)]],
    const device float* bounds [[buffer(2)]],
    const device atomic_uint* z_buffer [[buffer(3)]],
    device metal::uchar* image [[buffer(4)]],
    constant CloudParameters& p [[buffer(5)]],
    metal::uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= uint(p.width) || gid.y >= uint(p.height) ||
        int(gid.x) % p.stride != 0 || int(gid.y) % p.stride != 0) return;
    const int index = int(gid.y) * p.width + int(gid.x);
    const float3 point = points[index].xyz;
    if (!cloud_point_valid(point, bounds, p)) return;
    const float3 camera = rotate_cloud(point, p);
    if (camera.z <= 0.05f) return;
    const float focal = 0.5f * float(p.width) / tan(p.fov * 0.5f);
    const int u = int(round(0.5f * float(p.width) + focal * camera.x / camera.z));
    const int v = int(round(0.5f * float(p.height) + focal * camera.y / camera.z));
    const uint depth = as_type<uint>(camera.z);
    const int source_index = index * p.source_channels;
    const metal::uchar red = source[source_index];
    const metal::uchar green = p.source_channels == 3 ? source[source_index + 1] : red;
    const metal::uchar blue = p.source_channels == 3 ? source[source_index + 2] : red;
    for (int oy = -p.radius; oy <= p.radius; ++oy)
        for (int ox = -p.radius; ox <= p.radius; ++ox) {
            const int x = u + ox, y = v + oy;
            if (x < 0 || x >= p.width || y < 0 || y >= p.height) continue;
            const int target = y * p.width + x;
            const uint nearest = atomic_load_explicit(
                &z_buffer[target], memory_order_relaxed);
            if (depth <= nearest) {
                image[target * 3] = red;
                image[target * 3 + 1] = green;
                image[target * 3 + 2] = blue;
            }
        }
}
'''



class MetalBackend:
    """Stereo SAD matching and filters on Apple GPUs via Metal compute."""

    name: ClassVar[str] = 'metal'
    capabilities: ClassVar[BackendCapabilities] = BackendCapabilities(
        compute=True, presentation=True, stages=_STAGES,
        capture_layouts=_CAPTURE_LAYOUTS,
        notes=('native Metal preview keeps processed frames on device',),
        option_ranges=(
            OptionCapability(StageKind.DISPARITY, 'block_size', maximum=31),
            OptionCapability(
                StageKind.DENOISING, 'template_window_size',
                minimum=1, maximum=15, odd=True),
            OptionCapability(
                StageKind.MEDIAN_BLUR, 'ksize',
                minimum=1, maximum=15, odd=True),
            OptionCapability(
                StageKind.MORPH_CLOSE, 'kernel_size',
                minimum=1, maximum=15, odd=True),
            OptionCapability(StageKind.TEMPORAL, 'window', maximum=15),
        ),
        native_outputs=_STAGES, host_export_cost='readback',
        optional_views=frozenset({'left_window', 'right_window'}))

    @classmethod
    def _load_metal(cls) -> Any:
        if sys.platform != 'darwin':
            raise BackendUnavailable('Metal is only available on macOS')
        try:
            return importlib.import_module('Metal')
        except (ImportError, OSError) as exc:
            raise BackendUnavailable(
                'install the Metal extra with '
                '`uv pip install -e ".[metal]"`: ' + str(exc)) from exc

    @classmethod
    def _system_device(cls) -> tuple[Any, Any]:
        metal = cls._load_metal()
        device = metal.MTLCreateSystemDefaultDevice()
        if device is None:
            raise BackendUnavailable('no Metal-compatible GPU was found')
        return metal, device

    @classmethod
    def is_available(cls) -> bool:
        return cls.unavailable_reason() == ''

    @classmethod
    def unavailable_reason(cls) -> str:
        try:
            cls._system_device()
        except BackendUnavailable as exc:
            return str(exc)
        return ''

    @classmethod
    def preflight_options(cls, plan: PipelinePlan, options: Any) -> None:
        capabilities = cls.capabilities
        capabilities.require_option(
            StageKind.DISPARITY, 'block_size',
            plan.disparity_options.block_size)
        for stage in plan.stages:
            stage_options = stage.options
            if (isinstance(stage_options, DenoiseOptions) and
                    stage_options.enabled):
                capabilities.require_option(
                    stage.kind, 'template_window_size',
                    stage_options.template_window_size)
            elif (isinstance(stage_options, MedianBlurOptions) and
                  stage_options.enabled):
                capabilities.require_option(
                    stage.kind, 'ksize', stage_options.ksize)
            elif (isinstance(stage_options, MorphCloseOptions) and
                  stage_options.enabled):
                capabilities.require_option(
                    stage.kind, 'kernel_size', stage_options.kernel_size)
            elif (isinstance(stage_options, TemporalOptions) and
                  stage_options.enabled and
                  stage_options.method == 'median'):
                capabilities.require_option(
                    stage.kind, 'window', stage_options.window)

    def __init__(self, plan: PipelinePlan, geometry: StereoGeometry,
                 options: Any = None):
        self.preflight_options(plan, options)
        self.metal, self.device = self._system_device()
        self.plan = plan
        self.geometry = geometry
        self.queue = self.device.newCommandQueue()
        if self.queue is None:
            raise BackendUnavailable('could not create a Metal command queue')
        library, error = self.device.newLibraryWithSource_options_error_(
            _SHADER, None, None)
        if library is None:
            raise BackendUnavailable(f'could not compile Metal shader: {error}')
        self.pipelines: dict[str, Any] = {}
        for name in (
                'stereo_sad', 'dog_luma', 'rectify_luma', 'rectify_rgb',
                'rgb_to_luma', 'capture_luma',
                'reproject_points', 'metric_depth', 'image_to_rgb',
                'visualize_luma',
                'crop_bytes', 'visualize_scalar', 'visualize_depth_color',
                'visualize_disparity_color', 'filter_u8', 'filter_f32',
                'resize_u8', 'resize_f32', 'temporal_ema', 'temporal_median',
                'scale_f32', 'validity_f32', 'point_validity', 'filter_points',
                'flip_horizontal',
                'lr_consistency', 'apply_validity', 'clear_cloud',
                'project_cloud', 'draw_cloud'):
            function = library.newFunctionWithName_(name)
            if function is None:
                raise BackendUnavailable(
                    f'Metal shader function {name} is missing')
            pipeline, error = (
                self.device.newComputePipelineStateWithFunction_error_(
                    function, None))
            if pipeline is None:
                raise BackendUnavailable(
                    f'could not create Metal pipeline {name}: {error}')
            self.pipelines[name] = pipeline

        self.shared_options = self.metal.MTLResourceStorageModeShared
        self.private_options = self.metal.MTLResourceStorageModePrivate
        disparity_options = plan.disparity_options
        self.min_disparity = disparity_options.min_disparity
        self.num_disparities = disparity_options.num_disparities
        self.block_size = disparity_options.block_size
        self.uniqueness_ratio = disparity_options.uniqueness_ratio
        self.temporal_buffers: dict[str, Any] = {}
        self.temporal_histories: dict[str, list[Any]] = {}
        self.temporal_parameters: dict[
            str, tuple[TemporalOptions, tuple[int, int, bytes]]] = {}
        self.capture_buffers: dict[int, tuple[np.ndarray, Any]] = {}
        self.pinned_capture: list[tuple[int, int]] = []
        self.q_buffers: dict[tuple[Any, bytes], Any] = {}
        self.zero_buffers: dict[tuple[int, int], Any] = {}
        self.left_map_x = self._upload_array(geometry.left_map_x)
        self.left_map_y = self._upload_array(geometry.left_map_y)
        self.right_map_x = self._upload_array(geometry.right_map_x)
        self.right_map_y = self._upload_array(geometry.right_map_y)

    def _alloc(self, size: int, private: bool = True) -> Any:
        options = self.private_options if private else self.shared_options
        buffer = self.device.newBufferWithLength_options_(size, options)
        if buffer is None:
            raise RuntimeError(
                f'could not allocate {size} bytes of Metal memory')
        return buffer

    def _host_buffer_array(self, buffer: Any, shape: tuple[int, ...],
                           dtype: Any) -> np.ndarray:
        size = int(np.prod(shape)) * np.dtype(dtype).itemsize
        if buffer.storageMode() == self.metal.MTLStorageModePrivate:
            staging = self._readback(buffer, size)
            return np.frombuffer(
                staging.contents().as_buffer(size),
                dtype=dtype).reshape(shape).copy()
        return np.frombuffer(buffer.contents().as_buffer(size),
                             dtype=dtype).reshape(shape)

    def _readback(self, buffer: Any, size: int) -> Any:
        staging = self._alloc(size, private=False)
        command = self.queue.commandBuffer()
        encoder = command.blitCommandEncoder()
        encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size_(
            buffer, 0, staging, 0, size)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        if command.error() is not None:
            raise RuntimeError(
                f'Metal buffer readback failed: {command.error()}')
        return staging

    def capture_host_buffer(self, spec: Any) -> Any | None:
        shape = ((spec.height, spec.width) if spec.channels == 1 else
                 (spec.height, spec.width, spec.channels))
        dtype = np.dtype(np.uint8)
        size = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        if size <= 0:
            return None
        buffer = self._alloc(size, private=False)
        array = self._host_buffer_array(buffer, shape, dtype)
        pointer = int(array.ctypes.data)
        if (_mlock_library is not None and pointer % _PAGE_SIZE == 0 and
                _mlock_library.mlock(pointer, size) == 0):
            self.pinned_capture.append((pointer, size))
        self.capture_buffers[pointer] = (array, buffer)
        return array

    def _release_capture_buffers(self) -> None:
        if _mlock_library is not None:
            for pointer, size in self.pinned_capture:
                _mlock_library.munlock(pointer, size)
        self.pinned_capture.clear()
        self.capture_buffers.clear()

    def _source_buffer(self, image: np.ndarray) -> Any:
        capture = self.capture_buffers.get(int(image.ctypes.data))
        if capture is not None and image.nbytes <= capture[1].length():
            return capture[1]
        return self._upload_array(image)

    def _upload_array(self, value: Any) -> Any:
        array = np.ascontiguousarray(value)
        buffer = self._alloc(array.nbytes, private=False)
        np.copyto(self._host_buffer_array(buffer, array.shape, array.dtype),
                  array)
        return buffer

    def _dispatch_1d(self, name: str, buffers: list[Any], count: int) -> None:
        command = self.queue.commandBuffer()
        encoder = command.computeCommandEncoder()
        encoder.setComputePipelineState_(self.pipelines[name])
        for index, buffer in enumerate(buffers):
            encoder.setBuffer_offset_atIndex_(buffer, 0, index)
        group_size = 256
        groups = self.metal.MTLSizeMake(
            (count + group_size - 1) // group_size, 1, 1)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(
            groups, self.metal.MTLSizeMake(group_size, 1, 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        if command.error() is not None:
            raise RuntimeError(f'Metal {name} kernel failed: {command.error()}')

    def _dispatch_2d(self, name: str, buffers: list[Any],
                     width: int, height: int) -> None:
        command = self.queue.commandBuffer()
        encoder = command.computeCommandEncoder()
        encoder.setComputePipelineState_(self.pipelines[name])
        for index, buffer in enumerate(buffers):
            encoder.setBuffer_offset_atIndex_(buffer, 0, index)
        group_width = 16
        group_height = 16
        groups = self.metal.MTLSizeMake(
            (width + group_width - 1) // group_width,
            (height + group_height - 1) // group_height, 1)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(
            groups, self.metal.MTLSizeMake(group_width, group_height, 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        if command.error() is not None:
            raise RuntimeError(f'Metal {name} kernel failed: {command.error()}')

    def _image(self, buffer: Buffer) -> MetalImage:
        if isinstance(buffer.data, MetalImage):
            return buffer.data
        array = np.ascontiguousarray(buffer.data)
        if array.ndim == 2:
            height, width = array.shape
            channels = 1
        elif array.ndim == 3:
            height, width, channels = array.shape
        else:
            raise ValueError(f'unsupported native image shape: {array.shape}')
        return MetalImage(self._upload_array(array), width, height, channels,
                          array.dtype)

    def _wrapper(self, image: MetalImage, role: BufferRole,
                 channel_order: str = 'gray', owner: Any = None) -> Buffer:
        layout = LayoutKind.HW if image.channels == 1 else LayoutKind.HWC
        dtype = np.dtype(image.dtype).name
        if role == BufferRole.VALIDITY:
            dtype = 'bool'
        return Buffer(image, BufferLayout(
            shape=image.shape, dtype=dtype, layout=layout,
            channels=image.channels, channel_order=channel_order,
            role=role, device='metal'),
            image.owner if owner is None else owner)

    def _points_wrapper(self, image: MetalImage) -> Buffer:
        return Buffer(image, BufferLayout(
            shape=(image.height, image.width, 3), dtype='float32',
            layout=LayoutKind.HWC, channels=3, channel_order='xyz',
            role=BufferRole.POINTS, device='metal',
            storage_shape=image.shape))

    def _filter(self, image: MetalImage, mode: int, window: int,
                h: float = 1.0, search_window: float = 1.0) -> MetalImage:
        if window <= 0 or window % 2 == 0 or window > 15:
            raise ValueError(
                'Metal filter window must be odd and between 1 and 15')
        output = self._alloc(
            image.width * image.height * image.channels *
            np.dtype(image.dtype).itemsize)
        dtype = np.dtype([
            ('width', np.int32), ('height', np.int32),
            ('window', np.int32), ('mode', np.int32),
            ('channels', np.int32),
            ('h', np.float32), ('spatial_sigma', np.float32)])
        params = np.zeros(1, dtype=dtype)
        params['width'], params['height'] = image.width, image.height
        params['window'], params['mode'] = window, mode
        params['channels'] = image.channels
        params['h'] = max(float(h), 1e-6)
        params['spatial_sigma'] = max(float(search_window) / 6.0, 1.0)
        parameters = self._upload_array(params)
        kernel = ('filter_u8' if image.dtype == np.dtype(np.uint8)
                  else 'filter_f32')
        self._dispatch_2d(
            kernel, [image.buffer, output, parameters],
            image.width, image.height)
        return MetalImage(output, image.width, image.height, image.channels,
                          image.dtype, image.eye_offset)

    def _resize(self, image: MetalImage, width: int,
                height: int) -> MetalImage:
        if (width, height) == (image.width, image.height):
            return image
        output = self._alloc(
            width * height * image.channels * np.dtype(image.dtype).itemsize)
        params = self._upload_array(np.asarray(
            [image.width, image.height, width, height, image.channels],
            dtype=np.int32))
        if image.dtype == np.dtype(np.float32):
            kernel = 'resize_f32'
        elif image.dtype == np.dtype(np.uint8):
            kernel = 'resize_u8'
        else:
            raise ValueError(f'cannot resize Metal dtype {image.dtype}')
        self._dispatch_2d(kernel, [image.buffer, output, params], width, height)
        return MetalImage(output, width, height, image.channels, image.dtype,
                          image.eye_offset)

    def _scale_disparity(self, image: MetalImage,
                         scale: float) -> MetalImage:
        output = self._alloc(image.width * image.height * 4)
        scale_buffer = self._upload_array(np.asarray(scale, dtype=np.float32))
        count = self._upload_array(np.asarray(
            image.width * image.height, dtype=np.int32))
        self._dispatch_1d(
            'scale_f32', [image.buffer, output, scale_buffer, count],
            image.width * image.height)
        return MetalImage(output, image.width, image.height, 1,
                          np.dtype(np.float32))

    def _pack_history(self, buffers: list[Any], byte_size: int) -> Any:
        packed = self._alloc(len(buffers) * byte_size)
        command = self.queue.commandBuffer()
        encoder = command.blitCommandEncoder()
        for index, source in enumerate(buffers):
            encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size_(
                source, 0, packed, index * byte_size, byte_size)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        if command.error() is not None:
            raise RuntimeError(f'Metal history copy failed: {command.error()}')
        return packed

    def _rectify_buffer(self, source: Any, input_width: int,
                        input_height: int, channels: int, eye_offset: int,
                        map_x: Any, map_y: Any) -> MetalImage:
        height, width = self.geometry.left_map_x.shape
        output_channels = 3 if channels == 3 else 1
        output = self._alloc(width * height * output_channels)
        parameters = self._upload_array(np.asarray(
            [input_width, input_height, channels, width, height, eye_offset],
            dtype=np.int32))
        kernel = 'rectify_rgb' if channels == 3 else 'rectify_luma'
        self._dispatch_2d(
            kernel, [source, map_x, map_y, output, parameters], width, height)
        return MetalImage(output, width, height, output_channels,
                          np.dtype(np.uint8))

    def _capture_luma(self, source: Any, width: int, height: int,
                      mode: int) -> Any:
        output = self._alloc(width * height)
        parameters = self._upload_array(np.asarray(
            [width, height, mode], dtype=np.int32))
        self._dispatch_2d(
            'capture_luma', [source, output, parameters], width, height)
        return output

    def _to_luma(self, image: MetalImage) -> MetalImage:
        if image.channels == 1:
            return image
        output = self._alloc(image.width * image.height)
        count = self._upload_array(np.asarray(
            image.width * image.height, dtype=np.int32))
        self._dispatch_1d(
            'rgb_to_luma', [image.buffer, output, count],
            image.width * image.height)
        return MetalImage(output, image.width, image.height, 1,
                          np.dtype(np.uint8))

    def _dog_luma(self, image: MetalImage) -> MetalImage:
        output = self._alloc(image.width * image.height)
        size = self._upload_array(np.asarray(
            [image.width, image.height], dtype=np.int32))
        gain = self._upload_array(np.asarray([16.0], dtype=np.float32))
        self._dispatch_2d(
            'dog_luma', [image.buffer, output, size, gain],
            image.width, image.height)
        return MetalImage(output, image.width, image.height, 1,
                          np.dtype(np.uint8))

    def _compute_disparity(self, left: MetalImage, right: MetalImage,
                           options: DisparityOptions | None = None
                           ) -> MetalImage:
        if (left.shape != right.shape or left.channels != 1 or
                right.channels != 1):
            raise ValueError('stereo inputs must be same-sized mono images')
        width, height = left.width, left.height
        output = self._alloc(width * height * np.dtype(np.float32).itemsize)
        min_disparity = (self.min_disparity if options is None
                         else options.min_disparity)
        num_disparities = (self.num_disparities if options is None
                           else options.num_disparities)
        block_size = self.block_size if options is None else options.block_size
        uniqueness_ratio = (self.uniqueness_ratio if options is None
                            else options.uniqueness_ratio)
        parameters = self._upload_array(np.asarray(
            [width, height, min_disparity, num_disparities,
             block_size // 2, uniqueness_ratio], dtype=np.int32))
        self._dispatch_2d(
            'stereo_sad', [left.buffer, right.buffer, output, parameters],
            width, height)
        return MetalImage(output, width, height, 1, np.dtype(np.float32))

    def _validity(self, image: MetalImage) -> MetalImage:
        output = self._alloc(image.width * image.height)
        count = self._upload_array(np.asarray(
            image.width * image.height, dtype=np.int32))
        self._dispatch_1d(
            'validity_f32', [image.buffer, output, count],
            image.width * image.height)
        return MetalImage(output, image.width, image.height, 1,
                          np.dtype(np.uint8))

    def _flip_horizontal(self, image: MetalImage) -> MetalImage:
        output = self._alloc(
            image.width * image.height *
            image.channels * np.dtype(image.dtype).itemsize)
        stride = image.channels * np.dtype(image.dtype).itemsize
        width_buf = self._upload_array(
            np.asarray(image.width, dtype=np.int32))
        height_buf = self._upload_array(
            np.asarray(image.height, dtype=np.int32))
        stride_buf = self._upload_array(
            np.asarray(stride, dtype=np.int32))
        self._dispatch_2d(
            'flip_horizontal',
            [image.buffer, output, width_buf, height_buf, stride_buf],
            image.width, image.height)
        return MetalImage(output, image.width, image.height, image.channels,
                          image.dtype)

    def _lr_consistency(self, disparity: MetalImage,
                        reverse_disparity: MetalImage,
                        tolerance: float = 1.0) -> MetalImage:
        if (disparity.width != reverse_disparity.width or
                disparity.height != reverse_disparity.height):
            raise ValueError('LR consistency inputs must have matching shapes')
        output = self._alloc(disparity.width * disparity.height)
        width_buf = self._upload_array(
            np.asarray(disparity.width, dtype=np.int32))
        height_buf = self._upload_array(
            np.asarray(disparity.height, dtype=np.int32))
        tolerance_buf = self._upload_array(
            np.asarray([tolerance], dtype=np.float32))
        self._dispatch_2d(
            'lr_consistency',
            [disparity.buffer, reverse_disparity.buffer, output,
             width_buf, height_buf, tolerance_buf],
            disparity.width, disparity.height)
        return MetalImage(output, disparity.width, disparity.height, 1,
                          np.dtype(np.uint8))

    def _apply_validity(self, disparity: MetalImage,
                        validity: MetalImage) -> MetalImage:
        count = disparity.width * disparity.height
        output = self._alloc(count * np.dtype(np.float32).itemsize)
        count_buf = self._upload_array(np.asarray(count, dtype=np.int32))
        self._dispatch_1d(
            'apply_validity',
            [disparity.buffer, validity.buffer, output, count_buf],
            count)
        return MetalImage(output, disparity.width, disparity.height, 1,
                          np.dtype(np.float32))

    def _point_validity(self, points: MetalImage, disparity: MetalImage,
                        input_validity: MetalImage | None = None
                        ) -> MetalImage:
        output = self._alloc(points.width * points.height)
        count = self._upload_array(np.asarray(
            points.width * points.height, dtype=np.int32))
        if input_validity is None:
            validity_buffer = points.buffer
            has_validity = self._upload_array(
                np.asarray(0, dtype=np.int32))
        else:
            validity_buffer = input_validity.buffer
            has_validity = self._upload_array(
                np.asarray(1, dtype=np.int32))
        self._dispatch_1d(
            'point_validity',
            [points.buffer, disparity.buffer, validity_buffer, output,
             has_validity, count],
            points.width * points.height)
        return MetalImage(output, points.width, points.height, 1,
                          np.dtype(np.uint8))

    def _q_buffer(self, disparity: DisparityFrame,
                  geometry: StereoGeometry) -> Any:
        q_matrix = disparity.effective_q(geometry.Q).astype(np.float32)
        key = (disparity.geometry.signature, q_matrix.tobytes())
        cached = self.q_buffers.get(key)
        if cached is None:
            cached = self._upload_array(q_matrix)
            self.q_buffers[key] = cached
        return cached

    def _reproject(self, disparity: MetalImage, q_buffer: Any) -> MetalImage:
        count = disparity.width * disparity.height
        output = self._alloc(count * 4 * np.dtype(np.float32).itemsize)
        width = self._upload_array(np.asarray(disparity.width, dtype=np.int32))
        height = self._upload_array(
            np.asarray(disparity.height, dtype=np.int32))
        self._dispatch_2d(
            'reproject_points',
            [disparity.buffer, q_buffer, output, width, height],
            disparity.width, disparity.height)
        return MetalImage(output, disparity.width, disparity.height, 4,
                          np.dtype(np.float32))

    def _crop_image(self, image: MetalImage, top: int, left: int,
                    right: int, bottom: int) -> MetalImage:
        if (min(top, left, right, bottom) < 0 or
                top + bottom >= image.height or
                left + right >= image.width):
            raise ValueError(
                'ROI edge distances must be nonnegative and leave at least '
                'one pixel in each dimension')
        width = image.width - left - right
        height = image.height - top - bottom
        output = self._alloc(
            width * height * image.channels * np.dtype(image.dtype).itemsize)
        parameters = self._upload_array(np.asarray(
            [image.width, image.height, image.channels,
             np.dtype(image.dtype).itemsize, top, left, width, height],
            dtype=np.int32))
        self._dispatch_2d(
            'crop_bytes', [image.buffer, output, parameters], width, height)
        return MetalImage(output, width, height, image.channels, image.dtype)

    def _temporal(
            self, image: MetalImage, options: TemporalOptions, stage_id: str,
            geometry_signature: tuple[int, int, bytes]) -> MetalImage:
        key = stage_id
        parameters = (options, geometry_signature)
        if self.temporal_parameters.get(key) != parameters:
            self.temporal_parameters[key] = parameters
            self.temporal_buffers.pop(key, None)
            self.temporal_histories.pop(key, None)
        if options.method == 'median':
            window = max(1, int(options.window))
            if window > 15:
                raise ValueError(
                    'Metal temporal median window cannot exceed 15')
            history = self.temporal_histories.setdefault(key, [])
            current_buffer = image.buffer
            byte_size = image.width * image.height * 4
            packed = (self._pack_history(history, byte_size)
                      if history else current_buffer)
            output = self._alloc(byte_size)
            params = self._upload_array(np.asarray(
                [image.width, image.height, len(history)], dtype=np.int32))
            self._dispatch_2d(
                'temporal_median',
                [image.buffer, packed, output, params],
                image.width, image.height)
            self.temporal_histories[key] = (
                [current_buffer] + history)[:window - 1]
            return MetalImage(output, image.width, image.height, 1,
                              np.dtype(np.float32))
        previous = self.temporal_buffers.get(key)
        if previous is None:
            self.temporal_buffers[key] = image.buffer
            return image
        output = self._alloc(image.width * image.height * 4)
        alpha = self._upload_array(np.asarray(
            float(options.alpha), dtype=np.float32))
        size = self._upload_array(np.asarray(
            [image.width, image.height], dtype=np.int32))
        self._dispatch_2d(
            'temporal_ema',
            [image.buffer, previous, output, alpha, size],
            image.width, image.height)
        self.temporal_buffers[key] = output
        return MetalImage(output, image.width, image.height, 1,
                          np.dtype(np.float32))

    def import_capture(self, frame: CapturedFrame) -> StereoPair:
        raw = np.asarray(frame.buffer.data)
        spec = frame.spec
        if spec.fourcc.upper() in ('YUYV', 'YUY2'):
            host = np.ascontiguousarray(raw, dtype=np.uint8)
            width, height = spec.width, spec.height
            source = self._source_buffer(host)
            if host.ndim == 3 and host.shape[2] == 2:
                source = self._capture_luma(source, width, height, 0)
            elif host.ndim == 2 and host.shape[1] == width * 2:
                source = self._capture_luma(source, width, height, 0)
            elif host.ndim == 3 and host.shape[2] == 3:
                source = self._capture_luma(source, width, height, 1)
            elif host.ndim == 2 and host.shape[1] == width:
                pass
            elif host.size == height * width * 3 // 2:
                pass
            else:
                raise ValueError(
                    f'unsupported Metal capture layout: {host.shape}')
            channels = 1
        else:
            host = np.ascontiguousarray(raw, dtype=np.uint8)
            if host.ndim == 3:
                if host.shape[2] not in (1, 2, 3):
                    raise ValueError(
                        f'unsupported Metal capture layout: {host.shape}')
                channels = int(host.shape[2])
            elif host.ndim == 2:
                channels = 1
            else:
                raise ValueError(
                    f'unsupported Metal capture layout: {host.shape}')
            height, width = host.shape[:2]
            source = self._source_buffer(host)
        geometry = FrameGeometry.identity(width, height)
        left = MetalImage(
            source, width, height, channels, np.dtype(np.uint8),
            owner=frame.lease)
        right = MetalImage(
            source, width, height, channels, np.dtype(np.uint8),
            spec.eye_width if channels != 2 else width // 2,
            owner=frame.lease)
        order = 'bgr' if channels == 3 else 'gray'
        return StereoPair(
            self._wrapper(
                left, BufferRole.RAW_EYE, order, owner=frame.lease),
            self._wrapper(
                right, BufferRole.RAW_EYE, order, owner=frame.lease),
            geometry, spec, frame.sequence, frame.timestamp)

    def import_pair(self, pair: StereoPair) -> StereoPair:
        if isinstance(pair.left.data, MetalImage):
            return pair
        return StereoPair(
            self._wrapper(self._image(pair.left), pair.left.layout.role,
                          pair.left.layout.channel_order),
            self._wrapper(self._image(pair.right), pair.right.layout.role,
                          pair.right.layout.channel_order),
            pair.geometry, pair.spec, pair.sequence, pair.timestamp)

    def rectify(self, pair: StereoPair) -> StereoPair:
        left_image = self._image(pair.left)
        right_image = self._image(pair.right)
        expected_width = self.geometry.left_map_x.shape[1]
        left_offset = left_image.eye_offset
        right_offset = right_image.eye_offset
        if left_image.width == expected_width:
            left_offset = 0
        if right_image.width == expected_width:
            right_offset = 0
        left = self._rectify_buffer(
            left_image.buffer, left_image.width, left_image.height,
            left_image.channels, left_offset,
            self.left_map_x, self.left_map_y)
        right = self._rectify_buffer(
            right_image.buffer, right_image.width, right_image.height,
            right_image.channels, right_offset,
            self.right_map_x, self.right_map_y)
        order = 'bgr' if left.channels == 3 else 'gray'
        width, height = left.width, left.height
        return StereoPair(
            self._wrapper(left, BufferRole.RECTIFIED_EYE, order),
            self._wrapper(right, BufferRole.RECTIFIED_EYE, order),
            FrameGeometry.identity(width, height),
            pair.spec, pair.sequence, pair.timestamp)

    def resize_pair(self, pair: StereoPair, width: int,
                    height: int) -> StereoPair:
        left = self._resize(self._image(pair.left), width, height)
        right = self._resize(self._image(pair.right), width, height)
        return StereoPair(
            self._wrapper(left, BufferRole.RECTIFIED_EYE,
                          pair.left.layout.channel_order),
            self._wrapper(right, BufferRole.RECTIFIED_EYE,
                          pair.right.layout.channel_order),
            pair.geometry.rescaled(width, height),
            pair.spec, pair.sequence, pair.timestamp)

    def resize_disparity(self, disparity: DisparityFrame, width: int,
                         height: int) -> DisparityFrame:
        image = self._image(disparity.data)
        scale = width / disparity.geometry.width
        resized = self._scale_disparity(self._resize(image, width, height),
                                        scale)
        return DisparityFrame(
            self._wrapper(resized, BufferRole.DISPARITY),
            disparity.geometry.rescaled(width, height, scale),
            self._wrapper(
                self._validity(resized), BufferRole.VALIDITY))

    def resize_buffer(self, buffer: Buffer, width: int,
                      height: int) -> Buffer:
        image = self._resize(self._image(buffer), width, height)
        return self._wrapper(image, buffer.layout.role,
                             buffer.layout.channel_order)

    def crop(self, buffer: Buffer, top: int, left: int,
             right: int, bottom: int) -> Buffer:
        image = self._crop_image(
            self._image(buffer), top, left, right, bottom)
        return self._wrapper(image, buffer.layout.role,
                             buffer.layout.channel_order)

    def denoise(self, buffer: Buffer, options: DenoiseOptions) -> Buffer:
        if not options.enabled:
            return buffer
        image = self._filter(
            self._image(buffer), 1, options.template_window_size,
            options.h, options.search_window_size)
        return self._wrapper(image, buffer.layout.role,
                             buffer.layout.channel_order)

    def median_blur(self, buffer: Buffer,
                    options: MedianBlurOptions) -> Buffer:
        if not options.enabled:
            return buffer
        image = self._filter(self._image(buffer), 0, options.ksize)
        return self._wrapper(image, buffer.layout.role,
                             buffer.layout.channel_order)

    def validity_mask(self, buffer: Buffer) -> Buffer:
        image = self._validity(self._image(buffer))
        return self._wrapper(image, BufferRole.VALIDITY)

    def morph_close(self, disparity: DisparityFrame,
                    options: MorphCloseOptions) -> DisparityFrame:
        if not options.enabled:
            return disparity
        image = self._image(disparity.data)
        size = options.kernel_size
        for _ in range(options.iterations):
            image = self._filter(image, 2, size)
        for _ in range(options.iterations):
            image = self._filter(image, 3, size)
        return DisparityFrame(
            self._wrapper(image, BufferRole.DISPARITY), disparity.geometry,
            self._wrapper(
                self._validity(image), BufferRole.VALIDITY))

    def temporal(self, stage_id: str, disparity: DisparityFrame,
                 options: TemporalOptions) -> DisparityFrame:
        if not options.enabled:
            return disparity
        image = self._temporal(
            self._image(disparity.data), options, stage_id,
            disparity.geometry.signature)
        return DisparityFrame(
            self._wrapper(image, BufferRole.DISPARITY), disparity.geometry,
            self._wrapper(
                self._validity(image), BufferRole.VALIDITY))

    def match(self, pair: StereoPair,
              options: DisparityOptions) -> DisparityFrame:
        left = self._to_luma(self._image(pair.left))
        right = self._to_luma(self._image(pair.right))
        if options.luma_prefilter == 'dog':
            left = self._dog_luma(left)
            right = self._dog_luma(right)
        disparity = self._compute_disparity(left, right, options)
        if options.num_disparities > 1:
            left_flip = self._flip_horizontal(left)
            right_flip = self._flip_horizontal(right)
            reverse_disparity = self._compute_disparity(
                right_flip, left_flip, options)
            reverse_disparity = self._flip_horizontal(reverse_disparity)
            validity = self._lr_consistency(disparity, reverse_disparity)
        else:
            validity = self._validity(disparity)
        # Zero out disparity where the final validity rejects it so that
        # data > 0 exactly matches validity (mirrors the CUDA backend).
        disparity = self._apply_validity(disparity, validity)
        return DisparityFrame(
            self._wrapper(disparity, BufferRole.DISPARITY), pair.geometry,
            self._wrapper(validity, BufferRole.VALIDITY))

    def filter_points(self, points: PointCloudFrame,
                      options: RoiOptions) -> PointCloudFrame:
        if not options.enabled:
            return points
        image = self._image(points.data)
        count = image.width * image.height
        output = self._alloc(count)
        if options.min is None or options.max is None:
            raise ValueError(
                'point-cloud ROI requires inclusive XYZ min and max')
        bounds = np.asarray(
            [*options.min, *options.max], dtype=np.float32)
        if points.validity is None:
            validity_source = image.buffer
            has_validity = 0
        else:
            validity_source = self._image(points.validity).buffer
            has_validity = 1
        self._dispatch_1d(
            'filter_points',
            [image.buffer, validity_source, output,
             self._upload_array(bounds),
             self._upload_array(np.asarray(has_validity, dtype=np.int32)),
             self._upload_array(np.asarray(count, dtype=np.int32))],
            count)
        validity = MetalImage(output, image.width, image.height, 1,
                              np.dtype(np.uint8))
        return PointCloudFrame(
            points.data, points.geometry,
            self._wrapper(validity, BufferRole.VALIDITY))

    def metric_depth(self, disparity: DisparityFrame,
                     geometry: StereoGeometry) -> MetricDepthFrame:
        image = self._image(disparity.data)
        q_buffer = self._q_buffer(disparity, geometry)
        count = image.width * image.height
        depth = self._alloc(count * np.dtype(np.float32).itemsize)
        validity = self._alloc(count)
        if disparity.validity is None:
            validity_source = image.buffer
            has_validity = self._upload_array(
                np.asarray(0, dtype=np.int32))
        else:
            validity_source = self._image(disparity.validity).buffer
            has_validity = self._upload_array(
                np.asarray(1, dtype=np.int32))
        size = self._upload_array(np.asarray(
            [image.width, image.height], dtype=np.int32))
        self._dispatch_2d(
            'metric_depth',
            [image.buffer, validity_source, depth, validity,
             q_buffer, has_validity, size],
            image.width, image.height)
        return MetricDepthFrame(
            self._wrapper(
                MetalImage(depth, image.width, image.height, 1,
                           np.dtype(np.float32)), BufferRole.DEPTH),
            disparity.geometry,
            self._wrapper(
                MetalImage(validity, image.width, image.height, 1,
                           np.dtype(np.uint8)), BufferRole.VALIDITY))

    def reproject(self, disparity: DisparityFrame,
                  geometry: StereoGeometry) -> PointCloudFrame:
        q_buffer = self._q_buffer(disparity, geometry)
        disparity_image = self._image(disparity.data)
        points = self._reproject(disparity_image, q_buffer)
        input_validity = (None if disparity.validity is None else
                          self._image(disparity.validity))
        validity = self._point_validity(
            points, disparity_image, input_validity)
        return PointCloudFrame(
            self._points_wrapper(points), disparity.geometry,
            self._wrapper(validity, BufferRole.VALIDITY))

    def export_host(self, buffer: Buffer,
                    color_order: str | None = None) -> HostArray:
        image = buffer.data
        if not isinstance(image, MetalImage):
            array = np.array(buffer.data, copy=True)
        else:
            array = self._host_buffer_array(
                image.buffer, image.shape, image.dtype).copy()
            if image.channels == 1 and array.ndim == 3:
                array = array[..., 0]
            if buffer.layout.role == BufferRole.VALIDITY:
                array = array.astype(bool)
            storage_shape = buffer.layout.storage_shape
            if (storage_shape is not None and
                    array.shape == tuple(storage_shape) and
                    array.ndim == len(buffer.layout.shape)):
                array = array[tuple(
                    slice(0, size) for size in buffer.layout.shape)]
        if (color_order is not None and array.ndim == 3 and
                array.shape[2] >= 3 and buffer.layout.role != BufferRole.POINTS):
            current = buffer.layout.channel_order
            if {current, color_order} == {'bgr', 'rgb'}:
                array = array[..., ::-1]
        return np.ascontiguousarray(array)

    def reset(self) -> None:
        self.temporal_buffers.clear()
        self.temporal_histories.clear()
        self.temporal_parameters.clear()
        self.q_buffers.clear()
        self.zero_buffers.clear()

    def synchronize(self) -> None:
        return None

    def close(self) -> None:
        self.reset()
        self._release_capture_buffers()

    def render_image(self, buffer: Buffer, mode: str,
                     roi: RoiOptions | None = None) -> Buffer:
        image = self._rgb_image(self._image(buffer), mode)
        if roi is not None and roi.enabled:
            image = self._crop_image(
                image, roi.top, roi.left, roi.right, roi.bottom)
        return self._wrapper(image, BufferRole.DISPLAY, 'bgr')

    def render_disparity(self, frame: DisparityFrame, mode: str,
                         roi: RoiOptions | None = None,
                         color: Buffer | None = None) -> Buffer:
        if mode == 'color':
            if color is None:
                raise ValueError(
                    'disparity.display=color requires an input color image')
            data = self._image(frame.data)
            source = self._resize(
                self._rgb_image(self._image(color), 'rgb'),
                data.width, data.height)
            output = self._alloc(data.width * data.height * 3)
            size = self._upload_array(np.asarray(
                [data.width, data.height], dtype=np.int32))
            parameters = self._visual_parameters('grayscale')
            self._dispatch_2d(
                'visualize_disparity_color',
                [data.buffer, source.buffer, output, parameters, size],
                data.width, data.height)
            image = MetalImage(output, data.width, data.height, 3,
                               np.dtype(np.uint8))
        else:
            image = self._rgb_image(self._image(frame.data), mode)
        if roi is not None and roi.enabled:
            image = self._crop_image(
                image, roi.top, roi.left, roi.right, roi.bottom)
        return self._wrapper(image, BufferRole.DISPLAY, 'bgr')

    def render_depth(self, frame: MetricDepthFrame, max_depth: float,
                     mode: str, roi: RoiOptions | None = None,
                     color: Buffer | None = None) -> Buffer:
        if max_depth <= 0:
            raise ValueError('depth.max_depth must be positive')
        image = self._image(frame.data)
        output = self._alloc(image.width * image.height * 3)
        size = self._upload_array(np.asarray(
            [image.width, image.height], dtype=np.int32))
        if mode == 'color':
            if color is None:
                raise ValueError(
                    'depth.display=color requires an input color image')
            source = self._resize(
                self._rgb_image(self._image(color), 'rgb'),
                image.width, image.height)
            parameters = self._visual_parameters('grayscale', max_depth)
            self._dispatch_2d(
                'visualize_depth_color',
                [image.buffer, source.buffer, output, parameters, size],
                image.width, image.height)
        else:
            parameters = self._visual_parameters(mode, max_depth)
            self._dispatch_2d(
                'visualize_scalar', [image.buffer, output, parameters, size],
                image.width, image.height)
        display = MetalImage(output, image.width, image.height, 3,
                             np.dtype(np.uint8))
        if roi is not None and roi.enabled:
            display = self._crop_image(
                display, roi.top, roi.left, roi.right, roi.bottom)
        return self._wrapper(display, BufferRole.DISPLAY, 'bgr')

    def render_pointcloud(self, frame: PointCloudFrame,
                          viewer: Any) -> Buffer:
        return self._render_pointcloud(frame, viewer)

    def _rgb_image(self, image: MetalImage, mode: str) -> MetalImage:
        if image.channels == 3 and image.dtype == np.dtype(np.uint8):
            if mode == 'rgb':
                return image
            image = self._to_luma(image)
        output = self._alloc(image.width * image.height * 3)
        size = self._upload_array(np.asarray(
            [image.width, image.height], dtype=np.int32))
        if image.dtype == np.dtype(np.float32):
            parameters = self._visual_parameters(mode)
            self._dispatch_2d(
                'visualize_scalar', [image.buffer, output, parameters, size],
                image.width, image.height)
        elif mode == 'heatmap':
            mode_buffer = self._upload_array(np.asarray(1, dtype=np.int32))
            self._dispatch_2d(
                'visualize_luma',
                [image.buffer, output, mode_buffer, size],
                image.width, image.height)
        else:
            count = self._upload_array(np.asarray(
                image.width * image.height, dtype=np.int32))
            self._dispatch_1d(
                'image_to_rgb', [image.buffer, output, count],
                image.width * image.height)
        return MetalImage(output, image.width, image.height, 3,
                          np.dtype(np.uint8))

    def _visual_parameters(self, mode: str,
                           max_depth: float | None = None) -> Any:
        parameters = np.zeros(1, dtype=np.dtype([
            ('low', np.float32), ('scale', np.float32),
            ('max_depth', np.float32),
            ('mode', np.int32), ('depth', np.int32)]))
        parameters['low'] = self.min_disparity
        parameters['scale'] = self.num_disparities
        parameters['max_depth'] = max_depth or 0.0
        parameters['mode'] = 0 if mode == 'grayscale' else 1
        parameters['depth'] = int(max_depth is not None)
        return self._upload_array(parameters)

    def _render_pointcloud(self, frame: PointCloudFrame,
                           viewer: Any) -> Buffer:
        image = self._image(frame.data)
        count = image.width * image.height
        canvas = self._alloc(count * 3)
        z_buffer = self._alloc(count * np.dtype(np.uint32).itemsize)
        cfg = viewer.cfg
        clear_params = np.asarray(
            [count, *[int(value) for value in cfg['background']]],
            dtype=np.int32)
        self._dispatch_1d(
            'clear_cloud',
            [canvas, z_buffer, self._upload_array(clear_params)], count)
        cloud_params = np.zeros(1, dtype=np.dtype([
            ('width', np.int32), ('height', np.int32),
            ('stride', np.int32), ('radius', np.int32),
            ('roi_count', np.int32), ('source_channels', np.int32),
            ('max_depth', np.float32),
            ('fov', np.float32), ('yaw', np.float32),
            ('pitch', np.float32), ('distance', np.float32)]))
        cloud_params['width'], cloud_params['height'] = (
            image.width, image.height)
        cloud_params['stride'] = max(1, int(cfg['stride']))
        cloud_params['radius'] = max(0, int(cfg['point_size']) // 2)
        cloud_params['roi_count'] = len(viewer.roi_bounds)
        source = getattr(viewer, 'source', None)
        if not isinstance(source, MetalImage):
            key = (image.width, image.height)
            zero = self.zero_buffers.get(key)
            if zero is None:
                zero = self._upload_array(np.zeros(
                    image.width * image.height, dtype=np.uint8))
                self.zero_buffers[key] = zero
            source = MetalImage(
                zero, image.width, image.height, 1, np.dtype(np.uint8))
        source = self._resize(source, image.width, image.height)
        cloud_params['source_channels'] = source.channels
        cloud_params['max_depth'] = float(cfg['max_depth'])
        cloud_params['fov'] = np.deg2rad(float(cfg['fov_deg']))
        cloud_params['yaw'], cloud_params['pitch'] = viewer.yaw, viewer.pitch
        cloud_params['distance'] = viewer.distance
        parameters = self._upload_array(cloud_params)
        if viewer.roi_bounds:
            bounds = np.asarray([
                np.concatenate((minimum, maximum))
                for minimum, maximum in viewer.roi_bounds], dtype=np.float32)
        else:
            bounds = np.zeros((1, 6), dtype=np.float32)
        bounds_buffer = self._upload_array(bounds)
        self._dispatch_2d(
            'project_cloud',
            [image.buffer, bounds_buffer, z_buffer, parameters],
            image.width, image.height)
        self._dispatch_2d(
            'draw_cloud',
            [image.buffer, source.buffer, bounds_buffer, z_buffer, canvas,
             parameters],
            image.width, image.height)
        return self._wrapper(
            MetalImage(canvas, image.width, image.height, 3,
                       np.dtype(np.uint8)), BufferRole.DISPLAY, 'bgr')
