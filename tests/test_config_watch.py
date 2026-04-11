from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from stereoscopia.config import save_config
from stereoscopia.config_watch import ConfigWatcher

_MTIME_NS = 1_700_000_000_000_000_000


def touch(path: Path) -> None:
    global _MTIME_NS
    _MTIME_NS += 1_000_000
    os.utime(path, ns=(_MTIME_NS, _MTIME_NS))


def write_config(path: Path, cfg: dict[str, Any]) -> None:
    path.write_text(json.dumps(cfg), encoding='utf-8')
    touch(path)


def test_save_config_round_trips_and_replaces_atomically(
        tmp_path: Path) -> None:
    path = tmp_path / 'config.json'
    cfg = {'version': 1, 'nested': {'values': [1, 2]}}

    save_config(path, cfg)

    assert json.loads(path.read_text(encoding='utf-8')) == cfg
    assert not (tmp_path / '.config.json.tmp').exists()


def test_watcher_returns_config_after_change(tmp_path: Path) -> None:
    path = tmp_path / 'config.json'
    write_config(path, {'version': 1})
    watcher = ConfigWatcher(path, lambda _message: None)

    assert watcher.poll() is None

    write_config(path, {'version': 2})

    assert watcher.poll() == {'version': 2}
    assert watcher.poll() is None


def test_watcher_reports_invalid_json_and_recovers(tmp_path: Path) -> None:
    path = tmp_path / 'config.json'
    write_config(path, {'version': 1})
    notices: list[str] = []
    watcher = ConfigWatcher(path, notices.append)

    path.write_text('{', encoding='utf-8')
    touch(path)

    assert watcher.poll() is None
    assert len(notices) == 1
    assert 'could not reload' in notices[0]
    assert watcher.poll() is None
    assert len(notices) == 1

    write_config(path, {'version': 3})

    assert watcher.poll() == {'version': 3}


def test_watcher_rejects_non_object_config(tmp_path: Path) -> None:
    path = tmp_path / 'config.json'
    write_config(path, {'version': 1})
    notices: list[str] = []
    watcher = ConfigWatcher(path, notices.append)

    path.write_text('[]', encoding='utf-8')
    touch(path)

    assert watcher.poll() is None
    assert len(notices) == 1
    assert 'must be a JSON object' in notices[0]


def test_watcher_detects_a_recreated_file(tmp_path: Path) -> None:
    path = tmp_path / 'config.json'
    write_config(path, {'version': 1})
    watcher = ConfigWatcher(path, lambda _message: None)
    path.unlink()

    assert watcher.poll() is None

    write_config(path, {'version': 2})

    assert watcher.poll() == {'version': 2}
