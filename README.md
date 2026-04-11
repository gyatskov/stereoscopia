# stereoscopia

stereoscopia (a.k.a. stereoslopia) - Heavily vibe-coded playground for stereo vision pipelines, mainly for the ELP 4MP USB stereo camera.

Some of the supported camera configurations:

```
      MJPG:
        3840x1080: 60, 30, 25, 20, 15, 10, 5 fps
        2560x720: 60, 30, 25, 20, 15, 10, 5 fps
        1600x600: 60, 30, 25, 20, 15, 10, 5 fps
        1280x480: 60, 30, 25, 20, 15, 10, 5 fps
        640x240: 60, 30, 25, 20, 15, 10, 5 fps
      YUYV:
        3840x1080: 1 fps
        2560x720: 5 fps
        1600x600: 10, 5 fps
        1280x480: 15, 10, 5 fps
        640x240: 60, 30, 25, 20, 15, 10, 5 fps
```
## Quick Start

With Git installed, bootstrap from the project directory:

```sh
# Linux / macOS
bash scripts/bootstrap.sh
```

```powershell
# Windows PowerShell
powershell -ExecutionPolicy Bypass -File scripts/bootstrap.ps1
```

The scripts install `uv` if needed, provision Python 3.11 through `uv`, reuse or create a
`.venv`, and install the project editable with all
backend, presentation, and AnyCalib dependencies. Rerunning is safe: existing
tools and the environment are retained, and satisfied packages are not
reinstalled. Linux/macOS needs `curl` or `wget` when `uv` is not installed. Internet
access is required for missing downloads, which can be several gigabytes (S2M2 weights).

`uv` is recommended but any distribution supporting the dependencies will work.
Just remember to prefix `pip` commands mentioned here with `uv`.

# Start

Start the application or calibration without activating the environment:

```sh
# Use default calibration
.venv/bin/python -m stereoscopia --backend opencv_cpu
# Create new calibration file
.venv/bin/python -m stereoscopia calibrate checkerboard --columns 9 --rows 6 --square-size 0.025
```

While running, the session watches the active `--config` file (default
`config.json`). Saving a valid configuration closes and rebuilds the camera,
backend, pipeline and presentation so the new pipeline is applied. Malformed
or invalid configurations are reported and the current pipeline continues
until the next change.

On Windows, replace `.venv/bin/python` with `.\.venv\Scripts\python.exe`.

For neural calibration, replace `checkerboard` with `anycalib`. The launch command
explicitly selects the CPU backend because the checked-in config selects Metal.

GPU drivers, a CUDA-enabled OpenCV build for `opencv_gpu`, and native system
libraries are not installed by these scripts. Linux GUI use may require your
distribution's OpenGL and GLFW packages (for example `libgl1`, `libglib2.0-0`,
and `libglfw3` on Debian/Ubuntu). CUDA backends need a compatible NVIDIA driver
and PyTorch build; see the backend sections below. Model weights may download
on first use. Classic calibration and the CPU backend need no GPU.


# Backends

Select a backend in `config.json` under `backend.name`, or override it from
the command line with `--backend`.

| Name           | Status       | Algorithm | Notes                                              |
|----------------|--------------|-----------|----------------------------------------------------|
| `opencv_cpu`   | implemented  | SGBM      | CPU implementation using `cv2.StereoSGBM`.         |
| `opencv_gpu`   | implemented  | SGM       | CUDA implementation using `cv2.cuda` (see below).  |
| `opencl`       | stub         | -         | Native OpenCL kernels, not implemented yet.        |
| `metal`        | implemented  | SAD BM    | On-device Metal processing and presentation after capture; OpenCV camera capture and calibration setup. |
| `pytorch_cuda` | implemented  | SAD BM    | PyTorch CUDA rectification, SAD matching, and reprojection. |
| `pytorch_s2m2` | implemented  | S2M2      | S2M2 XL pretrained stereo matching on CUDA.         |

Install the optional dependency closure for a backend with:

| Extra | Installs |
|---|---|
| `.[cuda]` | PyTorch CUDA compute plus CUDA/OpenGL native presentation (`cuda-bindings`, GLFW, PyOpenGL). |
| `.[metal]` | Metal compute plus native Metal presentation frameworks on macOS (`objc`/Cocoa/Metal/MetalKit). |
| `.[pytorch_s2m2]` | S2M2 compute plus CUDA/OpenGL native presentation. |
| `.[anycalib]` | Optional AnyCalib neural camera-calibration model. |
| `.[presentation]` | Native presenter dependencies only, for an existing compute install. |
| `.[all]` | Every optional backend and presentation dependency. |

Each backend extra can construct both its compute path and its declared native
presentation path; `opencv_cpu` and `opencv_gpu` use the base OpenCV dependency
and the host OpenCV presenter. Install with the project virtual environment, for
example `pip install -e ".[metal]"` or `pip install -e ".[pytorch_s2m2]"`.
The CUDA extras still require a CUDA-enabled PyTorch wheel selected for the
installed driver (see below).


## Live camera calibration

Calibration is a separate command that runs before depth-backend selection and
uses the same raw camera source and stereo splitter as the pipeline. Both modes
show both eyes in live preview windows; overlay corners appear when a
checkerboard is detected in either eye. `Space` accepts a synchronized pair,
`s` saves the current raw left and right input images as `L_<timestamp>.jpg`
and `R_<timestamp>.jpg` in the working directory, and `Esc` (also `q` or
closing a preview window) cancels without writing anything.

```sh
# Classic per-eye intrinsics plus fixed-intrinsics stereo solve
python -m stereoscopia calibrate checkerboard \
  --columns 9 --rows 6 --square-size 0.025

# AnyCalib pinhole intrinsics from several natural-scene views per eye
pip install -e ".[anycalib]"
python -m stereoscopia calibrate anycalib \
  --columns 9 --rows 6 --square-size 0.025
```

`--columns` and `--rows` are inner-corner counts, i.e. one less than the
number of printed squares in each direction. A board printed with 9 columns
and 7 rows of squares therefore uses `--columns 8 --rows 6`.
`--square-size` is the square width in metres. The commands accept `--pairs`,
`--views`, `--holdout`, `--model-id`, `--device`, `--config`, and `--output`.

The classic mode detects subpixel corners with OpenCV and calibrates each eye
from varied board poses. Detection accepts boards whose white fields run into a
white background without a printed quiet zone. The AnyCalib mode first collects
textured natural-scene views, validates every prediction, converts AnyCalib's
pixel-corner principal point to OpenCV's pixel-centre convention, and takes the
per-eye median before the board phase. AnyCalib estimates a zero-distortion
pinhole model; use the classic checkerboard workflow for strongly distorted
lenses. AnyCalib, its weights, PyTorch, and its network access are optional;
viewing the pipeline and the classic calibration mode do not import or download
them.

Both modes fit rotation and the full metric translation vector from board pairs
and hold out roughly one fifth of the accepted pairs. The report includes the
intrinsic and stereo fit errors, held-out reprojection RMS, and held-out
vertical disparity mismatch, so rectification can be judged on views the
solver did not see. Degenerate rigs, implausible intrinsics, and eye ordering
that puts the right eye left of the left eye are rejected.

The candidate is written to `<config stem>.calibrated.json` by default, never
to the active config. It preserves unrelated viewer, backend, and pipeline
settings and replaces only `calibration`. New calibrations store the measured
OpenCV `translation` vector, satisfying `X_right = R X_left + T`, and its norm
as `baseline`; existing configs without a translation keep using the scalar
baseline.

## Using the Disparity/Depth information

### Code-free

Use OBS studio to grab individual windows. This is useful if only visualization is relevant.

### Python

Step into the code and copy the buffers from GPU.

### Low-Level (TBD)

Shared memory access will be provided soon.
