from __future__ import annotations

import importlib
from typing import Any

from ...contracts import InputEvent
from .base import EVENT_CLOSE, EVENT_QUIT, EVENT_RESET, EVENT_ZOOM
from .cocoa_application import CocoaApplicationOwnership

objc: Any = importlib.import_module('objc')
Cocoa: Any = importlib.import_module('Cocoa')
Metal: Any = importlib.import_module('Metal')
MetalKit: Any = importlib.import_module('MetalKit')

_cocoa = CocoaApplicationOwnership()


_PRESENT_SHADER = r'''
kernel void present_rgb(
    const device metal::uchar* source [[buffer(0)]],
    metal::texture2d<float, metal::access::write> target [[texture(0)]],
    metal::uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= target.get_width() || gid.y >= target.get_height()) return;
    uint index = (gid.y * target.get_width() + gid.x) * 3;
    float3 rgb = float3(source[index], source[index + 1], source[index + 2]);
    target.write(float4(rgb / 255.0f, 1.0f), gid);
}
'''


class _MetalViewDelegate(Cocoa.NSObject, MetalKit.MTKViewDelegate):
    def initWithDisplay_name_(self, display: Any, name: str) -> Any:
        self = objc.super(_MetalViewDelegate, self).init()
        if self is None:
            return None
        self.display = display
        self.name = name
        return self

    def drawInMTKView_(self, view: Any) -> None:
        self.display.draw(self.name, view)

    def mtkView_drawableSizeWillChange_(self, view: Any,
                                        drawable_size: Any) -> None:
        pass


class MetalDisplay:
    def __init__(self, device: Any, queue: Any):
        self.device = device
        self.queue = queue
        self.windows: dict[str, tuple[Any, Any]] = {}
        self.delegates: dict[str, Any] = {}
        self.pending: dict[str, tuple[Any, int, int, Any]] = {}
        self.commands: list[tuple[Any, list[bool]]] = []
        self.events: list[InputEvent] = []
        self._closed: set[str] = set()
        self._closed_state = False
        try:
            self.app = _cocoa.acquire(Cocoa)
            library, error = device.newLibraryWithSource_options_error_(
                _PRESENT_SHADER, None, None)
            if library is None:
                raise RuntimeError(
                    f'could not compile Metal display shader: {error}')
            function = library.newFunctionWithName_('present_rgb')
            self.pipeline, error = (
                device.newComputePipelineStateWithFunction_error_(
                    function, None))
            if self.pipeline is None:
                raise RuntimeError(
                    f'could not create Metal display pipeline: {error}')
        except Exception:
            try:
                self.close()
            except Exception:
                pass
            raise

    def _window(self, name: str,
                window_size: tuple[int, int]) -> tuple[Any, Any]:
        existing = self.windows.get(name)
        if existing is not None:
            return existing
        width, height = window_size
        rect = Cocoa.NSMakeRect(0, 0, width, height)
        style = (Cocoa.NSWindowStyleMaskTitled |
                 Cocoa.NSWindowStyleMaskClosable |
                 Cocoa.NSWindowStyleMaskMiniaturizable |
                 Cocoa.NSWindowStyleMaskResizable)
        window = Cocoa.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            rect, style, Cocoa.NSBackingStoreBuffered, False)
        window.setTitle_(name)
        view = MetalKit.MTKView.alloc().initWithFrame_device_(
            rect, self.device)
        view.setPaused_(True)
        view.setEnableSetNeedsDisplay_(False)
        view.setFramebufferOnly_(False)
        delegate = _MetalViewDelegate.alloc().initWithDisplay_name_(self, name)
        view.setDelegate_(delegate)
        window.setContentView_(view)
        window.makeKeyAndOrderFront_(None)
        self.app.activateIgnoringOtherApps_(True)
        self.windows[name] = (window, view)
        self.delegates[name] = delegate
        return window, view

    def present(self, name: str, buffer: Any, width: int, height: int,
                window_size: tuple[int, int], owner: Any = None) -> None:
        _, view = self._window(name, window_size)
        previous = self.pending.get(name)
        if previous is not None and previous[3] is not None:
            previous[3].release()
        view.setDrawableSize_(Cocoa.NSMakeSize(width, height))
        self.pending[name] = (buffer, width, height, owner)
        view.draw()

    def draw(self, name: str, view: Any) -> None:
        self.commands = [
            (command, completed)
            for command, completed in self.commands if not completed]
        pending = self.pending.get(name)
        if pending is None:
            return
        buffer, width, height, owner = pending
        drawable = view.currentDrawable()
        if drawable is None:
            return
        self.pending[name] = (buffer, width, height, None)
        command = self.queue.commandBuffer()
        encoder = command.computeCommandEncoder()
        encoder.setComputePipelineState_(self.pipeline)
        encoder.setBuffer_offset_atIndex_(buffer, 0, 0)
        encoder.setTexture_atIndex_(drawable.texture(), 0)
        group = Metal.MTLSizeMake(16, 16, 1)
        groups = Metal.MTLSizeMake(
            (width + 15) // 16, (height + 15) // 16, 1)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_(groups, group)
        encoder.endEncoding()
        command.presentDrawable_(drawable)
        completed: list[bool] = []
        command.addCompletedHandler_(
            lambda _command: completed.append(True))
        try:
            if owner is not None:
                command.addCompletedHandler_(
                    lambda _command: owner.release())
            command.commit()
        except Exception:
            if owner is not None:
                owner.release()
            raise
        self.commands.append((command, completed))

    def set_window_title(self, name: str, title: str) -> None:
        window = self.windows.get(name)
        if window is not None:
            window[0].setTitle_(title)

    def poll_events(self) -> list[InputEvent]:
        self.app.updateWindows()
        while True:
            event = self.app.nextEventMatchingMask_untilDate_inMode_dequeue_(
                Cocoa.NSEventMaskAny, Cocoa.NSDate.distantPast(),
                Cocoa.NSDefaultRunLoopMode, True)
            if event is None:
                break
            if event.type() == Cocoa.NSKeyDown:
                chars = event.charactersIgnoringModifiers()
                if chars:
                    mapped = self._key_event(chars)
                    if mapped is not None:
                        self.events.append(mapped)
            self.app.sendEvent_(event)
        for name in list(self.windows):
            if name in self._closed:
                continue
            window, _ = self.windows[name]
            if window.isVisible():
                continue
            self._closed.add(name)
            self.events.append(InputEvent(EVENT_CLOSE, name=name))
        events = self.events
        self.events = []
        return events

    @staticmethod
    def _key_event(chars: str) -> InputEvent | None:
        if chars in ('q', 'Q') or chars[0] == '\x1b':
            return InputEvent(EVENT_QUIT)
        if chars in ('r', 'R'):
            return InputEvent(EVENT_RESET)
        if chars in ('+', '='):
            return InputEvent(EVENT_ZOOM, value=1.0)
        if chars in ('-', '_'):
            return InputEvent(EVENT_ZOOM, value=-1.0)
        return None

    def close(self) -> None:
        if self._closed_state:
            return
        self._closed_state = True
        first_error: Exception | None = None
        try:
            for command, completed in self.commands:
                if completed:
                    continue
                try:
                    command.waitUntilCompleted()
                except Exception as exc:
                    if first_error is None:
                        first_error = exc
            for window, _ in self.windows.values():
                window.orderOut_(None)
        finally:
            try:
                for _, _, _, owner in self.pending.values():
                    if owner is not None:
                        owner.release()
            finally:
                self.commands.clear()
                self.windows.clear()
                self.delegates.clear()
                self.pending.clear()
                self.events.clear()
                self._closed.clear()
                _cocoa.release()
        if first_error is not None:
            raise first_error
