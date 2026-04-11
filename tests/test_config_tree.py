from __future__ import annotations

import json
from typing import Any, Callable

import cv2

from stereoscopia.visualization import ConfigKeys, ConfigTreeViewer

WINDOW = {'window': 'config.json', 'width': 640, 'height': 900}


def make_viewer(cfg: dict[str, Any],
                on_apply: Callable[[dict[str, Any]], str | None] | None = None
                ) -> ConfigTreeViewer:
    viewer = ConfigTreeViewer(cfg, dict(WINDOW), on_apply=on_apply)
    viewer.expanded.update({
        ('pipeline',), ('pipeline', 1), ('pipeline', 1, 'disparity'),
        ('video',),
    })
    _ = viewer.render()
    return viewer


def row_index(viewer: ConfigTreeViewer, keys: ConfigKeys) -> int:
    return next(
        index for index, row in enumerate(viewer.rows) if row.keys == keys)


def click_row(viewer: ConfigTreeViewer, keys: ConfigKeys) -> None:
    index = row_index(viewer, keys)
    y = (viewer.header_height + (index - viewer.scroll_offset) *
         viewer.row_height + 4)
    viewer.on_mouse(cv2.EVENT_LBUTTONDOWN, 10, y, 0, None)


def type_text(viewer: ConfigTreeViewer, text: str) -> None:
    for character in text:
        assert viewer.on_key(ord(character))


def replace_text(viewer: ConfigTreeViewer, text: str) -> None:
    for _ in viewer.edit_buffer:
        _ = viewer.on_key(8)
    type_text(viewer, text)


def test_edit_integer_value_updates_config_and_applies() -> None:
    cfg: dict[str, Any] = {
        'pipeline': [
            {'capture': {}},
            {'disparity': {'block_size': 7}},
        ],
        'video': {},
    }
    applied: list[dict[str, Any]] = []
    viewer = make_viewer(cfg, applied.append)
    keys = ('pipeline', 1, 'disparity', 'block_size')

    click_row(viewer, keys)
    replace_text(viewer, '5')
    _ = viewer.on_key(13)

    assert cfg['pipeline'][1]['disparity']['block_size'] == 5
    assert applied == [cfg]
    assert viewer.edit_keys is None


def test_edit_string_value_uses_raw_text() -> None:
    cfg: dict[str, Any] = {'video': {'output': 'old.mp4'}}
    viewer = make_viewer(cfg)

    click_row(viewer, ('video', 'output'))
    replace_text(viewer, 'new.mp4')
    _ = viewer.on_key(13)

    assert cfg['video']['output'] == 'new.mp4'


def test_invalid_json_keeps_editing_and_leaves_config_unchanged() -> None:
    cfg: dict[str, Any] = {
        'pipeline': [
            {'capture': {}},
            {'disparity': {'block_size': 7}},
        ],
        'video': {},
    }
    viewer = make_viewer(cfg)
    keys = ('pipeline', 1, 'disparity', 'block_size')

    click_row(viewer, keys)
    replace_text(viewer, 'not-json')
    _ = viewer.on_key(13)

    assert cfg['pipeline'][1]['disparity']['block_size'] == 7
    assert viewer.edit_keys == keys
    assert viewer.status_error


def test_rejected_apply_reverts_the_value() -> None:
    cfg: dict[str, Any] = {
        'pipeline': [
            {'capture': {}},
            {'disparity': {'block_size': 7}},
        ],
        'video': {},
    }

    def reject(_cfg: dict[str, Any]) -> str:
        return 'invalid configuration: block size must be odd'

    viewer = make_viewer(cfg, reject)
    keys = ('pipeline', 1, 'disparity', 'block_size')

    click_row(viewer, keys)
    replace_text(viewer, '4')
    _ = viewer.on_key(13)

    assert cfg['pipeline'][1]['disparity']['block_size'] == 7
    assert viewer.edit_keys == keys
    assert viewer.status == 'invalid configuration: block size must be odd'


def test_committing_an_unchanged_value_does_not_apply() -> None:
    cfg: dict[str, Any] = {'video': {'output': 'old.mp4'}}
    applied: list[dict[str, Any]] = []
    viewer = make_viewer(cfg, applied.append)

    click_row(viewer, ('video', 'output'))
    _ = viewer.on_key(13)

    assert applied == []
    assert viewer.edit_keys is None
    assert viewer.status == 'unchanged'


def test_escape_cancels_editing() -> None:
    cfg: dict[str, Any] = {'video': {'output': 'old.mp4'}}
    viewer = make_viewer(cfg)

    click_row(viewer, ('video', 'output'))
    replace_text(viewer, 'discarded.mp4')
    _ = viewer.on_key(27)

    assert cfg['video']['output'] == 'old.mp4'
    assert viewer.edit_keys is None


def test_edit_empty_container_as_json() -> None:
    cfg: dict[str, Any] = {'backend': {}}
    viewer = make_viewer(cfg)

    click_row(viewer, ('backend',))
    replace_text(viewer, json.dumps({'opencv_cpu': {}}))
    _ = viewer.on_key(13)

    assert cfg['backend'] == {'opencv_cpu': {}}


def test_branch_click_expands_and_collapses() -> None:
    cfg: dict[str, Any] = {'video': {'output': 'old.mp4'}}
    viewer = make_viewer(cfg)

    click_row(viewer, ('video',))
    assert ('video',) not in viewer.expanded
    click_row(viewer, ('video',))
    assert ('video',) in viewer.expanded
