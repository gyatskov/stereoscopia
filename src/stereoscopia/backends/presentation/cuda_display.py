from __future__ import annotations

import importlib
from typing import Any

from ...contracts import InputEvent
from .base import (EVENT_CLOSE, EVENT_QUIT, EVENT_RESET, EVENT_ROTATE,
                   EVENT_ZOOM, PresentationDeviceMismatch)

_glfw_users = 0


def _acquire_glfw(glfw: Any) -> None:
    global _glfw_users
    if _glfw_users == 0 and not glfw.init():
        raise RuntimeError('GLFW could not initialize an OpenGL display')
    _glfw_users += 1


def _release_glfw(glfw: Any) -> None:
    global _glfw_users
    if _glfw_users == 0:
        return
    _glfw_users -= 1
    if _glfw_users == 0:
        glfw.terminate()


class CudaOpenGLDisplay:
    """Present CUDA RGB tensors through textures shared with OpenGL."""

    @staticmethod
    def unavailable_reason() -> str:
        for module_name in ('cuda.bindings.driver', 'glfw', 'OpenGL.GL'):
            try:
                importlib.import_module(module_name)
            except (ImportError, OSError) as exc:
                return (f'CUDA/OpenGL display dependency {module_name} is '
                        f'unavailable: {exc}')
        return ''

    @classmethod
    def probe_device(cls, device_index: int | None) -> bool:
        try:
            display = cls(1, 1, device_index, hidden=True)
        except PresentationDeviceMismatch:
            raise
        except Exception:
            return False
        try:
            display.close()
        except Exception:
            return False
        return True

    def __init__(self, width: int, height: int,
                 device_index: int | None = None, hidden: bool = False):
        self.glfw = importlib.import_module('glfw')
        self.gl = importlib.import_module('OpenGL.GL')
        self.driver = importlib.import_module('cuda.bindings.driver')
        self.width = width
        self.height = height
        self.windows: dict[str, dict[str, Any]] = {}
        self.events: list[InputEvent] = []
        self.dragging = False
        self.last_mouse = (0.0, 0.0)
        self._closed: set[str] = set()
        self._closed_state = False
        self._owns_glfw = False
        self._root_window: Any | None = None
        self.cuda_context: Any | None = None
        self.cuda_device: Any | None = None

        try:
            self._check(self.driver.cuInit(0))
            _acquire_glfw(self.glfw)
            self._owns_glfw = True
            if hidden:
                self._set_window_hidden(True)
            try:
                self._root_window = self.glfw.create_window(
                    width, height, 'CUDA display', None, None)
            finally:
                if hidden:
                    self._set_window_hidden(False)
            if not self._root_window:
                raise RuntimeError('GLFW could not create an OpenGL window')
            self.glfw.make_context_current(self._root_window)

            result, count, devices = self.driver.cuGLGetDevices(
                8, self.driver.CUGLDeviceList.CU_GL_DEVICE_LIST_ALL)
            self._check((result,))
            if count == 0:
                raise RuntimeError(
                    'the current OpenGL context is not connected to a CUDA '
                    'device')

            self.device_index = self._find_device_index(devices[0])
            if (device_index is not None and
                    self.device_index != device_index):
                raise PresentationDeviceMismatch(
                    f'CUDA compute device cuda:{device_index} is not '
                    'available to the OpenGL display; '
                    f'OpenGL is connected to cuda:{self.device_index}')
            device = self.driver.cuDeviceGet(self.device_index)[1]
            self.cuda_device = device
            self.cuda_context = self.driver.cuDevicePrimaryCtxRetain(device)[1]
            self._activate(self._root_window)
        except Exception:
            try:
                self.close()
            except Exception:
                pass
            raise

    def _set_window_hidden(self, hidden: bool) -> None:
        window_hint = getattr(self.glfw, 'window_hint', None)
        if window_hint is None:
            return
        if hidden:
            visible = getattr(self.glfw, 'VISIBLE', None)
            false = getattr(self.glfw, 'FALSE', None)
            if visible is not None and false is not None:
                window_hint(visible, false)
            return
        default = getattr(self.glfw, 'default_window_hints', None)
        if default is not None:
            default()

    def _find_device_index(self, gl_device: Any) -> int:
        count = self.driver.cuDeviceGetCount()[1]
        for index in range(count):
            device = self.driver.cuDeviceGet(index)[1]
            if int(device) == int(gl_device):
                return index
        raise RuntimeError(
            'could not map the OpenGL device to a CUDA device ordinal')

    def _check(self, result: tuple[Any, ...]) -> tuple[Any, ...]:
        error = result[0]
        if error != self.driver.CUresult.CUDA_SUCCESS:
            _, message = self.driver.cuGetErrorString(error)
            raise RuntimeError(f'CUDA/OpenGL interop failed: {message}')
        return result[1:]

    def _activate(self, window: Any) -> None:
        self.glfw.make_context_current(window)
        self._check(self.driver.cuCtxSetCurrent(self.cuda_context))

    def _create_texture(self, width: int, height: int) -> tuple[int, Any]:
        gl = self.gl
        texture = gl.glGenTextures(1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, texture)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER,
                           gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER,
                           gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S,
                           gl.GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T,
                           gl.GL_CLAMP_TO_EDGE)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8,
                        width, height, 0,
                gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, None)
        resource = self._check(self.driver.cuGraphicsGLRegisterImage(
            texture, gl.GL_TEXTURE_2D,
            self.driver.CUgraphicsRegisterFlags
            .CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD))[0]
        return texture, resource

    def _create_window(self, name: str,
                       texture_size: tuple[int, int]) -> dict[str, Any]:
        if not self.windows:
            window = self._root_window
            self.glfw.set_window_title(window, name)
        else:
            window = self.glfw.create_window(
                self.width, self.height, name, None, self._root_window)
        if not window:
            raise RuntimeError(f'could not create display window {name!r}')

        self._activate(window)
        self.glfw.set_key_callback(window, self._on_key)
        self.glfw.set_mouse_button_callback(window, self._on_mouse_button)
        self.glfw.set_cursor_pos_callback(window, self._on_cursor)
        self.glfw.set_scroll_callback(window, self._on_scroll)

        texture, resource = self._create_texture(*texture_size)
        state = {
            'window': window,
            'texture': texture,
            'resource': resource,
            'size': texture_size,
        }
        self.windows[name] = state
        return state

    def _on_key(self, window: Any, key: int, scancode: int,
                action: int, mods: int) -> None:
        if action != self.glfw.PRESS:
            return
        if key in (self.glfw.KEY_Q, self.glfw.KEY_ESCAPE):
            self.events.append(InputEvent(EVENT_QUIT))
        elif key == self.glfw.KEY_R:
            self.events.append(InputEvent(EVENT_RESET))
        elif key in (self.glfw.KEY_EQUAL, self.glfw.KEY_KP_ADD):
            self.events.append(InputEvent(EVENT_ZOOM, value=1.0))
        elif key in (self.glfw.KEY_MINUS, self.glfw.KEY_KP_SUBTRACT):
            self.events.append(InputEvent(EVENT_ZOOM, value=-1.0))

    def _on_mouse_button(self, window: Any, button: int,
                         action: int, mods: int) -> None:
        if button == self.glfw.MOUSE_BUTTON_LEFT:
            self.dragging = action == self.glfw.PRESS
            self.last_mouse = self.glfw.get_cursor_pos(window)

    def _on_cursor(self, window: Any, x: float, y: float) -> None:
        if self.dragging:
            dx, dy = x - self.last_mouse[0], y - self.last_mouse[1]
            self.last_mouse = (x, y)
            if dx:
                self.events.append(InputEvent(EVENT_ROTATE, 'yaw', float(dx)))
            if dy:
                self.events.append(InputEvent(EVENT_ROTATE, 'pitch', float(dy)))

    def _on_scroll(self, window: Any, x_offset: float,
                   y_offset: float) -> None:
        if y_offset:
            self.events.append(
                InputEvent(EVENT_ZOOM, value=1.0 if y_offset > 0 else -1.0))

    def present(self, name: str, image: Any) -> None:
        if image.device.type != 'cuda':
            raise ValueError('CUDA display expects a CUDA tensor')
        if image.dtype != importlib.import_module('torch').uint8:
            raise ValueError('CUDA display expects a uint8 RGB tensor')
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError('CUDA display expects an HxWx3 RGB tensor')

        image = image.contiguous()
        height, width, _ = image.shape
        state = self.windows.get(name)
        if state is None:
            state = self._create_window(name, (width, height))
        if state['size'] != (width, height):
            window = state['window']
            self._activate(window)
            self._check(self.driver.cuGraphicsUnregisterResource(
                state['resource']))
            self.gl.glDeleteTextures([state['texture']])
            state['texture'], state['resource'] = self._create_texture(
                width, height)
            state['size'] = (width, height)

        torch = importlib.import_module('torch')
        rgba = torch.empty((height, width, 4), dtype=torch.uint8,
                           device=image.device)
        rgba[:, :, :3] = image
        rgba[:, :, 3] = 255
        importlib.import_module('torch').cuda.synchronize(image.device)
        window = state['window']
        self._activate(window)
        driver = self.driver
        resource = state['resource']
        self._check(driver.cuGraphicsMapResources(1, resource, 0))
        try:
            cuda_array = self._check(
                driver.cuGraphicsSubResourceGetMappedArray(
                    resource, 0, 0))[0]
            copy = driver.CUDA_MEMCPY2D()
            copy.srcMemoryType = driver.CUmemorytype.CU_MEMORYTYPE_DEVICE
            copy.srcDevice = rgba.data_ptr()
            copy.srcPitch = width * 4
            copy.dstMemoryType = driver.CUmemorytype.CU_MEMORYTYPE_ARRAY
            copy.dstArray = cuda_array
            copy.WidthInBytes = width * 4
            copy.Height = height
            self._check(driver.cuMemcpy2D(copy))
        finally:
            self._check(driver.cuGraphicsUnmapResources(1, resource, 0))

        gl = self.gl
        framebuffer_width, framebuffer_height = self.glfw.get_framebuffer_size(
            window)
        gl.glViewport(0, 0, framebuffer_width, framebuffer_height)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)
        gl.glEnable(gl.GL_TEXTURE_2D)
        gl.glBindTexture(gl.GL_TEXTURE_2D, state['texture'])
        gl.glBegin(gl.GL_TRIANGLE_STRIP)
        gl.glTexCoord2f(0.0, 0.0)
        gl.glVertex2f(-1.0, 1.0)
        gl.glTexCoord2f(1.0, 0.0)
        gl.glVertex2f(1.0, 1.0)
        gl.glTexCoord2f(0.0, 1.0)
        gl.glVertex2f(-1.0, -1.0)
        gl.glTexCoord2f(1.0, 1.0)
        gl.glVertex2f(1.0, -1.0)
        gl.glEnd()
        gl.glDisable(gl.GL_TEXTURE_2D)
        self.glfw.swap_buffers(window)

    def poll_events(self) -> list[InputEvent]:
        self.glfw.poll_events()
        for name, state in list(self.windows.items()):
            if name in self._closed:
                continue
            window = state['window']
            if not self.glfw.window_should_close(window):
                continue
            self._closed.add(name)
            self.glfw.hide_window(window)
            self.events.append(InputEvent(EVENT_CLOSE, name=name))
        events = self.events
        self.events = []
        return events

    def set_window_title(self, name: str, title: str) -> None:
        state = self.windows.get(name)
        if state is not None:
            self.glfw.set_window_title(state['window'], title)

    def close(self) -> None:
        if self._closed_state or not hasattr(self, 'driver'):
            return
        self._closed_state = True
        first_error: Exception | None = None
        root_destroyed = False
        for state in self.windows.values():
            window = state['window']
            try:
                self.glfw.make_context_current(window)
                if self.cuda_context is not None:
                    self.driver.cuCtxSetCurrent(self.cuda_context)
                self.driver.cuGraphicsUnregisterResource(state['resource'])
                self.gl.glDeleteTextures([state['texture']])
                self.glfw.destroy_window(window)
            except Exception as exc:
                if first_error is None:
                    first_error = exc
            root_destroyed |= window == self._root_window
        self.windows.clear()
        self._closed.clear()
        self.events.clear()
        if self._root_window is not None:
            try:
                if not root_destroyed:
                    self.glfw.destroy_window(self._root_window)
            except Exception as exc:
                if first_error is None:
                    first_error = exc
            self._root_window = None
        if self.cuda_context is not None:
            self.cuda_context = None
            device = self.cuda_device
            self.cuda_device = None
            try:
                self._check(self.driver.cuDevicePrimaryCtxRelease(device))
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if self._owns_glfw:
            self._owns_glfw = False
            try:
                _release_glfw(self.glfw)
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error
