"""Host-owned snapshot and raw-video output."""

from __future__ import annotations

from typing import Any, Callable

import cv2

from .camera import camera_frame_for_video
from .contracts import Buffer, CapturedFrame


class OutputSink:
    """Write host snapshots and raw video through one host boundary."""

    def __init__(self, notify: Callable[[str], None],
                 writer: cv2.VideoWriter | None = None):
        self.notify = notify
        self.writer = writer
        self._native_snapshot_notice = False
        self._closed = False

    def write_video(self, captured: CapturedFrame) -> None:
        if self.writer is None:
            return
        spec = captured.spec
        capture_cfg = {
            'width': spec.width,
            'height': spec.height,
            'fourcc': spec.fourcc,
        }
        _ = self.writer.write(camera_frame_for_video(
            captured.buffer.data, capture_cfg))

    def save_snapshot(self, path: str, frame: Any) -> None:
        if not path:
            return
        if isinstance(frame, Buffer):
            if frame.layout.device != 'host':
                if not self._native_snapshot_notice:
                    self.notify(
                        'native presentation skips snapshots to avoid readback')
                    self._native_snapshot_notice = True
                return
            frame = frame.data
        _ = cv2.imwrite(path, frame)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        writer, self.writer = self.writer, None
        if writer is not None:
            writer.release()
