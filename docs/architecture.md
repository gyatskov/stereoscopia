## Architecture

`src/stereoscopia/contracts.py` is the neutral shared module used by both the
host and every backend. The host compiles configuration once into an immutable
`PipelinePlan`, then `Pipeline.run()` executes ordered stages by calling typed
`ComputeBackend` operations through the `BackendProvider` registry. The app does
not branch on backend names.

`StereoSession` owns camera, backend, pipeline, presenter, the host output sink
and viewer lifetimes through a transactional `ExitStack`. Compute backends
expose neutral frame buffers and operations; native presenters render those
buffers without requiring processed readback. Backends never import host
orchestration modules; native presenters may use shared presentation rendering
helpers and display drivers.

List the available backends and their status:

```
uv run poe list-backends
```

## Image and depth views

Presentation is configured independently in `config.json` (and
`config.cuda.json`):

- For direct luminance processing, set `pipeline.capture.fourcc` to `YUYV`,
  `width` to `1280`, `height` to `480`, and `fps` to `30` when using the camera
  mode that supports it. OpenCV RGB conversion is disabled for this format;
  matching uses the Y plane directly from packed YUYV or planar YUV420 raw
  buffers. Optional video recording converts raw YUV to BGR only at the
  encoding boundary.
- `pipeline.capture.index` selects the OpenCV camera device index. Set it to
  `0`, `1`, and so on in the `capture` object to choose a different camera.
- OpenCV may negotiate different dimensions, fps or a different fourcc than
  requested. The session records the actual width, height, fps and format, and
  the first valid frame locks the raw shape and decoder adapter (`yuyv-2lane`,
  `yuyv-packed`, `yuyv-planar`, `nv12-planar`, `i420-planar`, `bgr` or `gray`).
  Later shape or adapter changes fail before backend processing.
- `config_tree.enabled` opens an interactive tree window for the loaded config.
  Click branches to expand or collapse them, use the mouse wheel to scroll, and
  click a value to edit it inline. Press Enter to save the change (the config
  file is rewritten and the pipeline restarts) or Esc to cancel. String values
  are edited as raw text; other values use JSON syntax. `config_tree.width` and
  `config_tree.height` set its initial size.
- `video.show_left_window` and `video.show_right_window` enable the camera
  windows. Set `video.left_display` and `video.right_display` to `rgb`,
  `grayscale`, or `heatmap`. Camera windows and per-eye snapshots show the
  full rectified eye views, captured immediately after rectification and
  before ordered effects or ROI. Color disparity, color depth, and point-cloud
  rendering use the aligned left color image from the same processing chain.
- The `pipeline` array declares processing stages in order: `capture`,
  `denoising`, `downsample`, `disparity`, `upsample`, `median_blur`,
  `morph_close`, `temporal`, `depth`, and `roi`. Stage settings are stored in
  the corresponding one-key object. Effect stages, including `roi`, can be
  repeated; each occurrence runs in its listed order.
- `pipeline.disparity.display` selects `grayscale`, `heatmap`, or `color` for
  the disparity map; `color` shows the aligned input image faded toward black
  as disparity decreases.
- `pipeline.downsample.enabled` optionally reduces the rectified image size
  before matching; `scale` sets the width and height multiplier (for example,
  `0.5`). `pipeline.upsample.enabled` restores disparity to the rectified
  image size after matching. Disparity values are scaled with width so
  calibrated depth remains consistent.
- `pipeline.denoising`, `pipeline.downsample`, `pipeline.upsample`,
  `pipeline.median_blur`, `pipeline.morph_close`, and `pipeline.temporal` each
  have an `enabled` toggle and are disabled by default.
- `pipeline.depth.mode` selects a metric depth `image` or a `pointcloud` view.
  For an image, `pipeline.depth.display` selects `grayscale`, `heatmap`, or
  `color`; `color` shows the aligned input image faded toward black as depth
  increases. Point-cloud rendering always uses input-image colors.
  `pipeline.depth.max_depth` sets the displayed range in meters.
- `denoising` applies to the 2D signal produced by preceding stages, including
  image, disparity, or depth-image signals. It cannot target a point cloud.
- `median_blur` applies to the 2D signal produced by preceding stages, so it
  can filter image, disparity, or depth-image data. It cannot target a
  point cloud.
- An ROI is a repeatable pipeline effect with no target field: it applies to
  the signal produced by the preceding stage. Image, disparity, and depth-image
  signals use `top`, `left`, `right`, and `bottom` pixel distances; point-cloud
  signals use inclusive XYZ `min` and `max` bounds in meters in the rectified
  camera coordinate frame. The `depth.mode` setting determines whether the
  depth stage produces an image or point cloud. Multiple ROIs apply in order.
- Point-cloud rendering options such as stride, point size, and camera motion
  are set under `viewer_3d`.

### Processing order and geometry

Every camera captured frame is decoded and split into the two eyes, then both eyes
are rectified with maps built from the calibration scaled to the negotiated
capture size. Rectification always happens first: ordered pipeline effects and
ROI stages operate on rectified data, and `left_rect`/`right_rect` retain the
post-rectification views used by the camera windows and per-eye snapshots.

Each working frame carries a `FrameGeometry` whose 4x4 transform maps local
`(x, y, disparity, 1)` coordinates into the full rectified calibrated grid. A
ROI composes a translation, and downsample/upsample compose the inverse scale.
Disparity resizing also scales disparity values by the width ratio, so
disparity keeps its calibrated meaning after resampling. Metric depth and
reprojection use `effective_Q = Q @ transform`, so cropped and rescaled frames
map back to the same camera coordinates as the full rectified frame.

Point clouds are expressed in the rectified camera coordinate frame in meters.
A `StereoResult` retains its buffers: reprojecting a retained result after
newer frames have been processed returns the same coordinates.

### Metric depth and display clipping

`depth.mode: image` computes metric Z through the effective calibrated `Q`
rows, not a fixed `f * B / d` shortcut. For a zero-disparity calibration this
reduces to `Z = f * B / d`. Depth filters and ROI stages run on the unclipped
metric depth; `depth.max_depth` only limits what is shown in depth and
point-cloud rendering. It does not change stored depth values or reprojected
point coordinates.

### Validity masks

Every disparity and depth result carries an explicit validity mask alongside
its data, and so does every point cloud. For disparity and scalar depth frames
the rule is `valid = isfinite(value) and value > 0`. Consumers combine the
mask with the data instead of inferring validity from values alone, and masks
are refreshed after value-changing filters such as denoising, median blur,
morphology, temporal filtering and disparity resize.

Point clouds use the finite alternative: `valid = isfinite(x, y, z)` combined
with the disparity mask. Point coordinates may legitimately be negative or
zero. Point-cloud ROI intersects the requested XYZ bounds and the existing
mask without changing or compacting the point buffer. Image buffers do not
carry validity masks.

### Filter semantics

The CPU implementation is the reference for spatial effect stages:

- `median_blur` uses a square window of the configured odd `ksize`. Edge pixels
  are replicated (`BORDER_REPLICATE`) on CPU, CUDA and Metal. The CPU path uses
  the same replicated-window median for floating-point kernels larger than 5,
  where OpenCV's built-in median is unavailable.
- `morph_close` uses OpenCV's `MORPH_ELLIPSE` footprint. For a square element
  of size `2 * radius + 1`, each row's horizontal half-width is
  `round(radius * sqrt(1 - (dy / radius) ** 2))`; out-of-frame pixels behave
  like replicated edges. Multiple `iterations` perform all dilations first and
  then all erosions, matching
  `cv2.morphologyEx(..., MORPH_CLOSE, ..., iterations=N)`. Metal accepts odd
  kernel sizes up to 15.
- `temporal` with `method: median` keeps the last `window` observations per
  stage ID, ignores invalid observations, averages the two middle valid values
  for even counts, and returns `0` when no observation is valid. EMA seeds from
  the first frame and retains the previous value where the current frame is
  invalid.
- `denoising` is the intentional approximation exception. `opencv_cpu` and
  `opencv_gpu` use OpenCV non-local means; `pytorch_cuda` and `metal` use a
  bilateral-style filter with the same template/search window and strength
  settings. Their outputs are not pixel-equivalent. Use `opencv_cpu` or
  `opencv_gpu` when non-local-means output is required.

## Native previews and readback

CUDA and Metal compute backends keep image, disparity, depth and point-cloud
previews in native storage and hand them to native presenters without
exporting processed frames to the host. Point-cloud rasterization happens on
the device for both backends. Compute and presentation availability are
reported separately by `--list-backends`.

Host access is explicit and limited to:

- Camera capture uploads. The host output sink writes raw-video recording from
  the captured frame and writes already-rendered host snapshots.
- OpenCV fallback presentation, used when native presentation is unavailable
  or fails. The session prints one notice and then renders exported host
  buffers.
- Native snapshots: device-resident frames are skipped instead of being read
  back, and the host output sink reports the skip once.

No path implicitly reads processed frames back for preview.

## Verification

The default suite is deterministic and CPU-only: it does not require a GPU,
camera, display, model checkpoint or network.

Tasks are defined once in `pyproject.toml` under `[tool.poe.tasks]` and run with
[poethepoet](https://poethepoet.natn.io/) on every platform: `uv run poe <task>`
(or `.venv/bin/poe <task>`). The `Makefile` is a thin Unix wrapper around the
same tasks, so `make <task>` is equivalent where `make` is available.

| Command | Selection |
|---|---|
| `poe test` | CPU correctness: `-m "not hardware and not presentation and not performance and not middlebury"` |
| `poe test-hardware` | accelerator backends and device contracts: `-m "hardware and not presentation and not performance and not middlebury"` |
| `poe test-presentation` | display/window-system tests: `-m presentation` |
| `poe test-performance` | timing benchmarks: `-m performance` |
| `poe test-middlebury` | opt-in Middlebury 2021 regression: `-m middlebury` |
| `poe test-all` | every test, including the lanes above |
| `poe typecheck` | `mypy` over `src` and `tests` |

The hardware lane runs CUDA and S2M2 scenarios when those devices and a local
S2M2 checkpoint are present; verification never downloads the checkpoint
automatically. Metal and OpenCV GPU tests skip when their environment is
unavailable instead of silently substituting another backend. The
presentation and performance lanes are likewise explicit and are not part of
ordinary correctness validation.

### Middlebury 2021 regression

`tests/test_middlebury_regression.py` is a realistic, opt-in regression that
downloads the [Middlebury 2021 mobile stereo
dataset](https://vision.middlebury.edu/stereo/data/scenes2021/) into a local
cache and runs **every system-available compute backend** against the
Middlebury-provided calibration and ground-truth disparity. Each backend uses
its own checked-in `config.test.<backend>.json` (capture, disparity and metric
depth stages); the test injects the scene's image size and a backend-legal
`num_disparities` from `calib.txt` at runtime. The rectified views use identity
remap maps and a `Q` reproducing `Z = f * B / (d + doffs)`, so the full pipeline
(rectify → match → metric depth) runs on real data. Disparity is scored against
`disp0.pfm` with valid-overlap, bad-3-pixel rate and masked SSIM floors.

The lane is marked `middlebury` (and `hardware`), excluded from the default and
hardware lanes, and additionally gated behind an environment flag so even
`poe test-all` stays offline unless explicitly enabled:

```sh
STEREOSCOPIA_MIDDLEBURY=1 uv run poe test-middlebury
```

| Variable | Meaning |
|---|---|
| `STEREOSCOPIA_MIDDLEBURY` | enable downloads and run the lane (`1`/`true`/`yes`/`on`) |
| `STEREOSCOPIA_MIDDLEBURY_SCENES` | comma-separated scenes (default `artroom1`; any of the 24 scenes) |
| `STEREOSCOPIA_MIDDLEBURY_CACHE` | cache dir (default `~/.cache/stereoscopia/middlebury2021`) |
| `STEREOSCOPIA_MIDDLEBURY_MIN_OVERLAP` / `_MAX_BAD3` / `_MIN_SSIM` | regression floors (defaults `0.05` / `0.70` / `0.20`) |

Downloads are cached per scene (`calib.txt`, `im0.png`, `im1.png`, `disp0.pfm`)
and reused on later runs; network or decode failures skip the case rather than
failing it. Backends without a `config.test.<backend>.json` or whose device is
unavailable are skipped.

The same tasks run on Windows without `make`, from the repository root:

```powershell
uv run poe test
uv run poe typecheck
```

`poe test-update` regenerates the CPU golden fixtures and is not a validation
command; review any output change against the intended semantics before
updating goldens. Pre-rewrite fixtures are retained under
`tests/reference/pre_rewrite/`, and `tests/test_groundtruth_review.py` explains
every accepted change. The current verification snapshot and outstanding
hardware evidence are recorded in `rewrite-gap.md`.

## OpenCV GPU

`opencv_gpu` requires an OpenCV build with CUDA support and the
`opencv_contrib` cudastereo module (`cv2.cuda.createStereoSGM`). The stock
PyPI `opencv-python` wheels do not include CUDA, so build OpenCV from source
with `-D WITH_CUDA=ON` and `opencv_contrib`, or use a CUDA-enabled build.

`opencv_gpu` uses `StereoSGM`, so `disparity.num_disparities` must be `64`,
`128` or `256`. Its extra options live in `config.json`:

```json
"backend": {
  "name": "opencv_gpu",
  "opencv_gpu": {
    "mode": "hh4",
    "p1": 10,
    "p2": 120
  }
}
```

`mode` can be `hh4` (four-path, faster) or `hh` (eight-path, slower).

## Metal

On macOS, install the optional PyObjC binding with
`pip install -e ".[metal]"`, then set `backend.name` to `metal` in the
configuration or pass `--backend metal`. Metal kernels perform capture luma
unpacking, rectification, windowed SAD matching with left-right consistency,
configured image/disparity filters, point-cloud ROI filtering, reprojection,
metric-depth computation, visualization, and point-cloud rendering. Capture
frames land in a shared Metal buffer that the GPU reads directly, so after
capture every stage — including rendering — stays on the accelerator. MetalKit
presents device buffers directly to native drawables without copying results to
CPU memory. OpenCV remains the host-side camera capture and calibration-map
setup dependency. Device snapshots are skipped by the host output sink rather
than reading processed frames back from the GPU.

## PyTorch CUDA backend

`pytorch_cuda` requires a CUDA-enabled PyTorch installation and a working NVIDIA
driver. Install the optional dependencies with `pip install -e ".[cuda]"`,
then install a CUDA-enabled PyTorch wheel if the selected wheel is CPU-only.
The backend does not depend on OpenCV's CUDA modules. The camera frame is
uploaded once, after which denoising, rectification, disparity matching,
post-processing, temporal filtering, depth reprojection, point-cloud
rasterization, and image/disparity/depth/point-cloud display stay on the GPU.
Display uses CUDA/OpenGL texture interop. Camera capture and raw video encoding
still use OpenCV on the host; per-eye JPEG snapshots are not written in CUDA
mode because doing so would require downloading processed images. Denoising
uses a bilateral-style filter and is not pixel-equivalent to the CPU backend's
non-local-means filter. CUDA matching is simpler and generally less accurate
than SGBM; use `opencv_cpu` or `opencv_gpu` when SGBM quality is preferred.

Install the PyTorch build that matches the installed CUDA driver and runtime
using the instructions at <https://pytorch.org/get-started/locally/>. PyTorch
is optional and is only needed when selecting this backend.

Example for CUDA 13.4:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu134
```


Select it in `config.json` or from the command line:

```
python -m stereoscopia --backend pytorch_cuda
```

## S2M2 XL backend

Install the optional S2M2 package and a CUDA-enabled PyTorch build:

```powershell
pip install -e ".[pytorch_s2m2]"
```

Select it with `python -m stereoscopia --backend pytorch_s2m2`. On first use,
the 406 MB XL checkpoint `CH384NTR3.pth` downloads into
`~/.cache/stereoscopia/pytorch_s2m2/`. Set
`backend.pytorch_s2m2.checkpoint` to an existing checkpoint path to use a
pre-fetched copy. The backend uses the XL architecture with three refinement
iterations and mixed-precision inference by default; `device` and
`mixed_precision` are configurable under `backend.pytorch_s2m2`.

S2M2 source and weights are licensed CC BY-NC 4.0 for non-commercial purposes.
See the [upstream license](https://github.com/junhong-3dv/s2m2/blob/main/LICENSE.md)
and [model card](https://huggingface.co/minimok/s2m2) before use.

## Older CUDA Compute Capabilities

For older compute capabilities, the previously tested package versions were:

```
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 -f https://download.pytorch.org/whl/torch_stable.html
```

