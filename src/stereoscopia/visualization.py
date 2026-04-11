from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np

from .arrays import Array

ConfigKey = str | int
ConfigKeys = tuple[ConfigKey, ...]
ConfigApplier = Callable[[dict[str, Any]], str | None]


@dataclass
class ConfigRow:
    label: str
    value: Any
    depth: int
    keys: ConfigKeys
    children: bool
    has_children: bool


class ConfigTreeViewer:
    def __init__(self, cfg: dict[str, Any], window_cfg: dict[str, Any], *,
                 on_apply: ConfigApplier | None = None):
        self.cfg = cfg
        self.on_apply = on_apply
        self.window = window_cfg['window']
        self.width = int(window_cfg['width'])
        self.height = int(window_cfg['height'])
        self.header_height = 54
        self.row_height = 24
        self.scroll_offset = 0
        self.expanded: set[ConfigKeys] = {()}
        self.rows: list[ConfigRow] = []
        self.edit_keys: ConfigKeys | None = None
        self.edit_buffer = ''
        self.edit_original: Any = None
        self.status = ''
        self.status_error = False

    def _build_rows(self) -> None:
        rows: list[ConfigRow] = []

        def append_node(label: str, value: Any, depth: int,
                        keys: ConfigKeys) -> None:
            children = isinstance(value, (dict, list))
            has_children = children and bool(value)
            rows.append(ConfigRow(
                label, value, depth, keys, children, has_children))
            if not has_children or keys not in self.expanded:
                return
            items = value.items() if isinstance(value, dict) else enumerate(value)
            for key, child in items:
                append_node(str(key), child, depth + 1, keys + (key,))

        append_node(str(self.window), self.cfg, 0, ())
        self.rows = rows

    @staticmethod
    def _value_text(value: Any) -> str:
        if isinstance(value, dict):
            return f'{{{len(value)}}}'
        if isinstance(value, list):
            return f'[{len(value)}]'
        return json.dumps(value, ensure_ascii=True, separators=(',', ':'))

    @staticmethod
    def _edit_text(value: Any) -> str:
        if isinstance(value, str):
            return value
        return json.dumps(value, ensure_ascii=True, separators=(',', ':'))

    @staticmethod
    def _parse_value(text: str, original: Any) -> Any:
        if isinstance(original, str):
            return text
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f'invalid JSON: {exc.msg}') from None

    @staticmethod
    def _path_text(keys: ConfigKeys) -> str:
        return '/'.join(('config.json', *(str(key) for key in keys)))

    def _get_value(self, keys: ConfigKeys) -> Any:
        value: Any = self.cfg
        for key in keys:
            value = value[key]
        return value

    def _set_value(self, keys: ConfigKeys, value: Any) -> None:
        target: Any = self.cfg
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value

    @staticmethod
    def _truncate(text: str, max_chars: int, *, tail: bool = False) -> str:
        if len(text) <= max_chars:
            return text
        if max_chars <= 3:
            return text[:max_chars]
        if tail:
            return '...' + text[-(max_chars - 3):]
        return text[:max_chars - 3] + '...'

    def _visible_count(self) -> int:
        return max(1, (self.height - self.header_height) // self.row_height)

    def _reveal(self, keys: ConfigKeys, visible_count: int,
                max_scroll: int) -> None:
        index = next(
            (position for position, row in enumerate(self.rows)
             if row.keys == keys), None)
        if index is None:
            return
        if index < self.scroll_offset:
            self.scroll_offset = index
        elif index >= self.scroll_offset + visible_count:
            self.scroll_offset = index - visible_count + 1
        self.scroll_offset = min(max(0, self.scroll_offset), max_scroll)

    def render(self) -> Array:
        self._build_rows()
        visible_count = self._visible_count()
        max_scroll = max(0, len(self.rows) - visible_count)
        self.scroll_offset = min(max(0, self.scroll_offset), max_scroll)
        if self.edit_keys is not None:
            self._reveal(self.edit_keys, visible_count, max_scroll)

        canvas = np.full((self.height, self.width, 3), (28, 31, 34),
                         dtype=np.uint8)
        cv2.rectangle(canvas, (0, 0), (self.width, self.header_height),
                      (42, 47, 51), thickness=-1)
        cv2.putText(canvas, str(self.window), (14, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (236, 240, 242),
                    1, cv2.LINE_AA)
        if self.edit_keys is not None:
            path = self._path_text(self.edit_keys)
            if self.status:
                hint = f'editing {path} | {self.status}'
                color = ((100, 100, 230) if self.status_error
                         else (150, 220, 255))
            else:
                hint = f'editing {path} | Enter save | Esc cancel'
                color = (150, 220, 255)
        elif self.status:
            hint = self.status
            color = (100, 100, 230) if self.status_error else (150, 220, 150)
        else:
            hint = 'click a value to edit; Enter saves, Esc cancels'
            color = (160, 170, 175)
        hint = self._truncate(hint, max(8, (self.width - 28) // 8))
        cv2.putText(canvas, hint, (14, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

        for visible_index, row in enumerate(
                self.rows[self.scroll_offset:self.scroll_offset + visible_count]):
            y = self.header_height + visible_index * self.row_height
            text_x = 12 + row.depth * 20
            if visible_index % 2 == 1:
                cv2.rectangle(canvas, (0, y), (self.width, y + self.row_height),
                              (32, 36, 39), thickness=-1)
            editing = row.keys == self.edit_keys
            if editing:
                cv2.rectangle(canvas, (0, y), (self.width, y + self.row_height),
                              (52, 78, 96), thickness=-1)
            marker = 'v' if row.keys in self.expanded else '>'
            if not row.has_children:
                marker = ' '
            text = f'{marker} {row.label}'
            if row.children:
                text += f' {self._value_text(row.value)}'
            elif editing:
                text += f' : {self.edit_buffer}|'
            else:
                text += f' : {self._value_text(row.value)}'
            max_chars = max(8, (self.width - text_x - 12) // 9)
            text = self._truncate(text, max_chars, tail=editing)
            if editing:
                color = (150, 220, 255)
            elif row.children:
                color = (118, 205, 190)
            else:
                color = (222, 226, 229)
            cv2.putText(canvas, text, (text_x, y + 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, color,
                        1, cv2.LINE_AA)

        if max_scroll:
            track_x = self.width - 6
            track_height = self.height - self.header_height
            thumb_height = max(24, int(track_height * visible_count /
                                       len(self.rows)))
            thumb_y = self.header_height + int(
                (track_height - thumb_height) * self.scroll_offset / max_scroll)
            cv2.rectangle(canvas, (track_x, self.header_height),
                          (track_x + 2, self.height), (57, 62, 66), -1)
            cv2.rectangle(canvas, (track_x - 1, thumb_y),
                          (track_x + 3, thumb_y + thumb_height),
                          (124, 137, 142), -1)
        return canvas

    def _start_edit(self, row: ConfigRow) -> None:
        if not row.keys:
            return
        self.edit_keys = row.keys
        self.edit_original = self._get_value(row.keys)
        self.edit_buffer = self._edit_text(self.edit_original)
        self.status = ''
        self.status_error = False

    def _commit_edit(self) -> bool:
        keys = self.edit_keys
        if keys is None:
            return True
        try:
            value = self._parse_value(self.edit_buffer, self.edit_original)
        except ValueError as exc:
            self.status = str(exc)
            self.status_error = True
            return False
        if (type(value) is type(self.edit_original) and
                value == self.edit_original):
            self.edit_keys = None
            self.edit_buffer = ''
            self.edit_original = None
            self.status = 'unchanged'
            self.status_error = False
            return True
        self._set_value(keys, value)
        error = None
        if self.on_apply is not None:
            try:
                error = self.on_apply(self.cfg)
            except Exception as exc:
                error = f'could not apply configuration: {exc}'
        if error is not None:
            self._set_value(keys, self.edit_original)
            self.status = error
            self.status_error = True
            return False
        self.edit_keys = None
        self.edit_buffer = ''
        self.edit_original = None
        self.status = 'applied; restarting pipeline'
        self.status_error = False
        return True

    def _cancel_edit(self) -> None:
        self.edit_keys = None
        self.edit_buffer = ''
        self.edit_original = None
        self.status = 'edit cancelled'
        self.status_error = False

    def on_key(self, key: int) -> bool:
        if self.edit_keys is None:
            return False
        if key in (10, 13):
            _ = self._commit_edit()
        elif key == 27:
            self._cancel_edit()
        elif key in (8, 127):
            self.edit_buffer = self.edit_buffer[:-1]
        elif 32 <= key <= 126:
            self.edit_buffer += chr(key)
        return True

    def on_mouse(self, event: int, x: int, y: int, flags: int,
                 param: Any) -> None:
        visible_count = self._visible_count()
        max_scroll = max(0, len(self.rows) - visible_count)
        if event == cv2.EVENT_MOUSEWHEEL:
            self.scroll_offset = int(np.clip(
                self.scroll_offset - (3 if flags > 0 else -3),
                0, max_scroll))
            return
        if event == cv2.EVENT_RBUTTONDOWN and self.edit_keys is not None:
            self._cancel_edit()
            return
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if self.edit_keys is not None and not self._commit_edit():
            return
        if y < self.header_height:
            return
        index = self.scroll_offset + (y - self.header_height) // self.row_height
        if index >= len(self.rows):
            return
        row = self.rows[index]
        if row.has_children:
            if row.keys in self.expanded:
                self.expanded.remove(row.keys)
            else:
                self.expanded.add(row.keys)
        elif row.keys:
            self._start_edit(row)
