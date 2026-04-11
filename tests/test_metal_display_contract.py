from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from stereoscopia.backends.metal import MetalBackend, MetalImage
from stereoscopia.contracts import BufferRole, CaptureLease

_MODULE_NAME = 'stereoscopia.backends.presentation.metal_display'


class FakeApplication:
    def __init__(self) -> None:
        self.policies: list[object] = []
        self.launches = 0

    def setActivationPolicy_(self, policy: object) -> None:
        self.policies.append(policy)

    def finishLaunching(self) -> None:
        self.launches += 1

    def activateIgnoringOtherApps_(self, _active: bool) -> None:
        pass

    def updateWindows(self) -> None:
        pass


class FakeNSObject:
    @classmethod
    def alloc(cls) -> 'FakeNSObject':
        return cls()

    def init(self) -> Any:
        return self


class FakeWindow:
    def __init__(self) -> None:
        self.visible = True

    @classmethod
    def alloc(cls) -> 'FakeWindow':
        return cls()

    def initWithContentRect_styleMask_backing_defer_(
            self, _rect: Any, _style: Any, _backing: Any,
            _defer: bool) -> 'FakeWindow':
        return self

    def setTitle_(self, _title: str) -> None:
        pass

    def setContentView_(self, _view: Any) -> None:
        pass

    def makeKeyAndOrderFront_(self, _sender: Any) -> None:
        self.visible = True

    def isVisible(self) -> bool:
        return self.visible

    def orderOut_(self, _sender: Any) -> None:
        self.visible = False


class FakeView:
    @classmethod
    def alloc(cls) -> 'FakeView':
        return cls()

    def initWithFrame_device_(self, _frame: Any,
                              _device: Any) -> 'FakeView':
        return self

    def setPaused_(self, _paused: bool) -> None:
        pass

    def setEnableSetNeedsDisplay_(self, _enabled: bool) -> None:
        pass

    def setFramebufferOnly_(self, _only: bool) -> None:
        pass

    def setDelegate_(self, _delegate: Any) -> None:
        pass

    def setDrawableSize_(self, _size: Any) -> None:
        pass

    def draw(self) -> None:
        pass

    def currentDrawable(self) -> Any:
        return SimpleNamespace(texture=lambda: object())


class FakeEncoder:
    def __getattr__(self, _name: str) -> Any:
        return lambda *_args: None


class FakeCommand:
    def __init__(self, queue: 'FakeQueue') -> None:
        self.queue = queue
        self.completions: list[Any] = []

    def computeCommandEncoder(self) -> FakeEncoder:
        return FakeEncoder()

    def addCompletedHandler_(self, callback: Any) -> None:
        self.completions.append(callback)

    def presentDrawable_(self, _drawable: Any) -> None:
        pass

    def commit(self) -> None:
        self.queue.commands.append(self)

    def waitUntilCompleted(self) -> None:
        self.queue.drains += 1
        self.queue.complete_command(self)


class FakeQueue:
    def __init__(self) -> None:
        self.commands: list[FakeCommand] = []
        self.drains = 0

    def commandBuffer(self) -> FakeCommand:
        return FakeCommand(self)

    def complete_command(self, command: FakeCommand) -> None:
        if command not in self.commands:
            return
        self.commands.remove(command)
        callbacks = command.completions
        command.completions = []
        for callback in callbacks:
            callback(command)

    def complete(self) -> None:
        for command in list(self.commands):
            self.complete_command(command)


class FakeLibrary:
    def newFunctionWithName_(self, _name: str) -> object:
        return object()


class FakeDevice:
    def newLibraryWithSource_options_error_(
            self, _source: str, _options: Any,
            _error: Any) -> tuple[FakeLibrary | None, str | None]:
        return FakeLibrary(), None

    def newComputePipelineStateWithFunction_error_(
            self, _function: Any,
            _error: Any) -> tuple[object | None, str | None]:
        return object(), None


class FailingDevice(FakeDevice):
    def newLibraryWithSource_options_error_(
            self, _source: str, _options: Any,
            _error: Any) -> tuple[None, str]:
        return None, 'shader failure'


class Owner:
    def __init__(self) -> None:
        self.releases = 0

    def release(self) -> None:
        self.releases += 1


def load_metal_display(
        monkeypatch: pytest.MonkeyPatch) -> Any:
    app = FakeApplication()
    cocoa = SimpleNamespace(
        NSApplicationActivationPolicyRegular='regular',
        NSApplication=SimpleNamespace(sharedApplication=lambda: app),
        NSObject=FakeNSObject,
        NSWindow=FakeWindow,
        NSBackingStoreBuffered=1,
        NSWindowStyleMaskTitled=1,
        NSWindowStyleMaskClosable=2,
        NSWindowStyleMaskMiniaturizable=4,
        NSWindowStyleMaskResizable=8,
        NSMakeRect=lambda x, y, width, height: (x, y, width, height),
        NSMakeSize=lambda width, height: (width, height),
    )
    metal_kit = SimpleNamespace(
        MTKViewDelegate=type('MTKViewDelegate', (), {}),
        MTKView=FakeView,
    )
    metal = SimpleNamespace(
        MTLSizeMake=lambda width, height, depth: (width, height, depth))
    monkeypatch.setitem(sys.modules, 'objc', SimpleNamespace(super=super))
    monkeypatch.setitem(sys.modules, 'Cocoa', cocoa)
    monkeypatch.setitem(sys.modules, 'Metal', metal)
    monkeypatch.setitem(sys.modules, 'MetalKit', metal_kit)
    sys.modules.pop(_MODULE_NAME, None)
    module = importlib.import_module(_MODULE_NAME)
    monkeypatch.delitem(sys.modules, _MODULE_NAME, raising=False)
    return module


def test_metal_display_shares_cocoa_ownership(
        monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_metal_display(monkeypatch)
    queue = FakeQueue()

    first = module.MetalDisplay(FakeDevice(), queue)
    second = module.MetalDisplay(FakeDevice(), queue)
    assert module._cocoa.users == 2

    first.close()
    first.close()
    assert module._cocoa.users == 1
    second.close()

    assert module._cocoa.users == 0


def test_metal_display_releases_cocoa_after_failed_construction(
        monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_metal_display(monkeypatch)
    queue = SimpleNamespace()

    with pytest.raises(RuntimeError, match='shader'):
        module.MetalDisplay(FailingDevice(), queue)

    assert module._cocoa.users == 0


def test_metal_display_retains_owner_until_completion(
        monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_metal_display(monkeypatch)
    queue = FakeQueue()
    display = module.MetalDisplay(FakeDevice(), queue)
    owner = Owner()
    try:
        display.present('left', object(), 4, 3, (4, 3), owner=owner)
        view = display.windows['left'][1]
        display.draw('left', view)

        assert owner.releases == 0
        queue.complete()
        assert owner.releases == 1
    finally:
        display.close()

    assert owner.releases == 1


def test_metal_display_releases_unsubmitted_owner_on_close(
        monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_metal_display(monkeypatch)
    queue = FakeQueue()
    display = module.MetalDisplay(FakeDevice(), queue)
    owner = Owner()

    display.present('left', object(), 4, 3, (4, 3), owner=owner)
    display.close()

    assert owner.releases == 1
    assert queue.commands == []
    assert queue.drains == 0


def test_metal_display_drains_submitted_commands_on_close(
        monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_metal_display(monkeypatch)
    queue = FakeQueue()
    display = module.MetalDisplay(FakeDevice(), queue)
    first_owner = Owner()
    second_owner = Owner()
    try:
        display.present('left', object(), 4, 3, (4, 3), owner=first_owner)
        view = display.windows['left'][1]
        display.draw('left', view)
        display.present('left', object(), 4, 3, (4, 3), owner=second_owner)
        display.draw('left', view)

        assert queue.drains == 0
        display.close()

        assert queue.drains == 2
        assert queue.commands == []
        assert first_owner.releases == 1
        assert second_owner.releases == 1
    finally:
        display.close()


def test_metal_image_owner_reaches_direct_display_buffer() -> None:
    lease = CaptureLease(lambda: None)
    image = MetalImage(
        object(), 4, 3, 3, np.dtype(np.uint8), owner=lease)
    backend = MetalBackend.__new__(MetalBackend)

    assert backend._rgb_image(image, 'rgb') is image
    display = backend._wrapper(image, BufferRole.DISPLAY, 'bgr')

    assert display.owner is lease
