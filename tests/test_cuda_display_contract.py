from __future__ import annotations

from typing import Any

import pytest

import stereoscopia.backends.presentation.cuda_display as display_module
from stereoscopia.backends.presentation.base import PresentationDeviceMismatch
from stereoscopia.backends.presentation.cuda_display import CudaOpenGLDisplay


class FakeDriver:
    CUDA_SUCCESS = 0

    class CUresult:
        CUDA_SUCCESS = 0

    class CUGLDeviceList:
        CU_GL_DEVICE_LIST_ALL = 1

    def __init__(self) -> None:
        self.retained: list[Any] = []
        self.released: list[Any] = []
        self.destroyed: list[Any] = []
        self.set_current_error = False

    def cuInit(self, _flags: int) -> tuple[int]:
        return (self.CUDA_SUCCESS,)

    def cuDeviceGetCount(self) -> tuple[int, int]:
        return self.CUDA_SUCCESS, 1

    def cuDeviceGet(self, _index: int) -> tuple[int, int]:
        return self.CUDA_SUCCESS, 100

    def cuGLGetDevices(self, _count: int,
                       _kind: int) -> tuple[int, int, list[int]]:
        return self.CUDA_SUCCESS, 1, [100]

    def cuDevicePrimaryCtxRetain(
            self, device: int) -> tuple[int, str]:
        context = f'context-{device}'
        self.retained.append(context)
        return self.CUDA_SUCCESS, context

    def cuDevicePrimaryCtxRelease(self, device: Any) -> tuple[int]:
        self.released.append(device)
        return (self.CUDA_SUCCESS,)

    def cuCtxSetCurrent(self, _context: Any) -> tuple[int]:
        if self.set_current_error:
            return (1,)
        return (self.CUDA_SUCCESS,)

    def cuCtxDestroy(self, context: Any) -> tuple[int]:
        self.destroyed.append(context)
        return (self.CUDA_SUCCESS,)

    def cuGetErrorString(self, _error: int) -> tuple[int, str]:
        return self.CUDA_SUCCESS, 'fake failure'


class FakeGlfw:
    def __init__(self) -> None:
        self.init_count = 0
        self.terminate_count = 0
        self.created = 0
        self.destroyed: list[Any] = []
        self.create_result: Any = None
        self.init_result = True

    def init(self) -> bool:
        self.init_count += 1
        return self.init_result

    def terminate(self) -> None:
        self.terminate_count += 1

    def create_window(self, *_args: Any) -> Any:
        self.created += 1
        if self.create_result is None:
            return object()
        return self.create_result

    def make_context_current(self, _window: Any) -> None:
        pass

    def set_window_title(self, _window: Any, _title: str) -> None:
        pass

    def destroy_window(self, window: Any) -> None:
        self.destroyed.append(window)


class FakeGl:
    def glDeleteTextures(self, _textures: Any) -> None:
        pass


class FakeModules:
    def __init__(self, driver: FakeDriver, glfw: FakeGlfw) -> None:
        self.modules = {
            'cuda.bindings.driver': driver,
            'glfw': glfw,
            'OpenGL.GL': FakeGl(),
        }

    def __call__(self, name: str) -> Any:
        return self.modules[name]


@pytest.fixture(autouse=True)
def reset_glfw_owners(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(display_module, '_glfw_users', 0)


def fake_modules(
        monkeypatch: pytest.MonkeyPatch,
        driver: FakeDriver | None = None,
        glfw: FakeGlfw | None = None) -> tuple[FakeDriver, FakeGlfw]:
    driver = driver or FakeDriver()
    glfw = glfw or FakeGlfw()
    monkeypatch.setattr(
        display_module.importlib, 'import_module', FakeModules(driver, glfw))
    return driver, glfw


def test_display_releases_the_retained_context(
        monkeypatch: pytest.MonkeyPatch) -> None:
    driver, glfw = fake_modules(monkeypatch)
    display = CudaOpenGLDisplay(320, 240)
    display.close()

    assert driver.retained == ['context-100']
    assert driver.released == [100]
    assert driver.destroyed == []


def test_display_close_is_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    driver, _ = fake_modules(monkeypatch)
    display = CudaOpenGLDisplay(320, 240)
    display.close()
    display.close()

    assert driver.released == [100]


def test_display_rolls_back_after_context_activation_failure(
        monkeypatch: pytest.MonkeyPatch) -> None:
    driver = FakeDriver()
    driver.set_current_error = True
    _, glfw = fake_modules(monkeypatch, driver=driver)

    with pytest.raises(RuntimeError, match='CUDA/OpenGL'):
        CudaOpenGLDisplay(320, 240)

    assert driver.retained == ['context-100']
    assert driver.released == [100]
    assert glfw.terminate_count == 1


def test_display_rejects_a_mismatched_compute_device(
        monkeypatch: pytest.MonkeyPatch) -> None:
    driver, glfw = fake_modules(monkeypatch)

    with pytest.raises(PresentationDeviceMismatch, match='device'):
        CudaOpenGLDisplay(320, 240, device_index=1)

    assert driver.retained == []
    assert glfw.terminate_count == 1


def test_probe_releases_a_temporary_context(
        monkeypatch: pytest.MonkeyPatch) -> None:
    driver, glfw = fake_modules(monkeypatch)

    assert CudaOpenGLDisplay.probe_device(0)

    assert driver.retained == ['context-100']
    assert driver.released == [100]
    assert glfw.terminate_count == 1


def test_probe_reports_gl_unavailable(
        monkeypatch: pytest.MonkeyPatch) -> None:
    glfw = FakeGlfw()
    glfw.init_result = False
    driver, _ = fake_modules(monkeypatch, glfw=glfw)

    assert not CudaOpenGLDisplay.probe_device(0)

    assert driver.retained == []
    assert glfw.terminate_count == 0


def test_glfw_stays_alive_for_another_display(
        monkeypatch: pytest.MonkeyPatch) -> None:
    driver, glfw = fake_modules(monkeypatch)
    first = CudaOpenGLDisplay(320, 240)
    second = CudaOpenGLDisplay(320, 240)

    first.close()
    assert glfw.terminate_count == 0
    second.close()
    assert glfw.terminate_count == 1
    assert driver.released == [100, 100]


@pytest.mark.hardware
@pytest.mark.presentation
def test_real_display_contexts_release_and_share_glfw() -> None:
    reason = CudaOpenGLDisplay.unavailable_reason()
    if reason:
        pytest.skip(reason)
    first = CudaOpenGLDisplay(64, 48, hidden=True)
    second: CudaOpenGLDisplay | None = None
    try:
        second = CudaOpenGLDisplay(64, 48, hidden=True)
        assert display_module._glfw_users == 2

        first.close()
        first.close()
        assert display_module._glfw_users == 1
    finally:
        if second is not None:
            second.close()
        first.close()
    assert display_module._glfw_users == 0
