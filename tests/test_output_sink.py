from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np

from stereoscopia.contracts import (Buffer, BufferLayout, BufferRole,
                                    LayoutKind)
from stereoscopia.output import OutputSink


def device_frame() -> Buffer:
    layout = BufferLayout(
        (4, 5, 3), 'uint8', LayoutKind.HWC, 3, 'bgr',
        BufferRole.DISPLAY, device='cuda')
    return Buffer(object(), layout)


def test_host_snapshot_is_written(tmp_path: Path) -> None:
    notices: list[str] = []
    sink = OutputSink(notices.append)
    frame = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    path = tmp_path / 'left.png'

    sink.save_snapshot(str(path), frame)

    written = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(written, frame)
    assert notices == []


def test_host_buffer_snapshot_writes_its_payload(tmp_path: Path) -> None:
    sink = OutputSink(lambda _message: None)
    frame = np.full((2, 3, 3), 7, dtype=np.uint8)
    path = tmp_path / 'right.png'

    sink.save_snapshot(
        str(path), Buffer.host(frame, BufferRole.DISPLAY, 'bgr'))

    written = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(written, frame)


def test_native_snapshot_is_skipped_once_without_readback(
        tmp_path: Path) -> None:
    notices: list[str] = []
    sink = OutputSink(notices.append)
    frame = device_frame()

    sink.save_snapshot(str(tmp_path / 'left.png'), frame)
    sink.save_snapshot(str(tmp_path / 'right.png'), frame)

    assert list(tmp_path.iterdir()) == []
    assert notices == [
        'native presentation skips snapshots to avoid readback']


def test_close_releases_the_writer_once() -> None:
    class FakeWriter:
        def __init__(self) -> None:
            self.released = 0

        def write(self, _frame: Any) -> None:
            pass

        def release(self) -> None:
            self.released += 1

    writer = FakeWriter()
    sink = OutputSink(
        lambda _message: None, cast(Any, writer))

    sink.close()
    sink.close()

    assert writer.released == 1
