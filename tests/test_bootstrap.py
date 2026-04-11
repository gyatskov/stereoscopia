from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(
    shutil.which('bash') is None
    or any(shutil.which(tool) is None for tool in ('dirname', 'sh', 'mkdir', 'cp')),
    reason='requires Bash and coreutils (dirname, sh, mkdir, cp)')
@pytest.mark.parametrize('existing_venv', [False, True])
@pytest.mark.parametrize('fail_install', [False, True])
@pytest.mark.parametrize('uv_source', ['path', 'local', 'cargo', 'curl', 'wget'])
def test_shell_bootstrap(
    tmp_path: Path, existing_venv: bool, fail_install: bool,
    uv_source: str) -> None:
    project = tmp_path / 'project with spaces'
    scripts = project / 'scripts'
    scripts.mkdir(parents=True)
    shutil.copyfile(ROOT / 'scripts' / 'bootstrap.sh', scripts / 'bootstrap.sh')
    if existing_venv:
        (project / '.venv').mkdir()
        (project / '.venv' / 'keep').touch()
    tools = tmp_path / 'tools'
    tools.mkdir()
    home = tmp_path / 'home'
    home.mkdir()
    for tool in ('dirname', 'sh', 'mkdir', 'cp'):
        executable = shutil.which(tool)
        assert executable is not None
        (tools / tool).symlink_to(executable)
    log = tmp_path / 'uv.jsonl'
    uv = {
        'path': tools / 'uv',
        'local': home / '.local' / 'bin' / 'uv',
        'cargo': home / '.cargo' / 'bin' / 'uv',
    }.get(uv_source, tmp_path / 'uv-template')
    uv.parent.mkdir(parents=True, exist_ok=True)
    uv.write_text(
        f'#!{sys.executable}\n'
        'import json, os, pathlib, sys\n'
        'with open(os.environ["UV_TEST_LOG"], "a") as stream:\n'
        '    stream.write(json.dumps(sys.argv[1:]) + "\\n")\n'
        'if sys.argv[1] == "venv":\n'
        '    pathlib.Path(".venv").mkdir()\n'
        'if sys.argv[1] == "pip" and os.environ["UV_TEST_FAIL"] == "1":\n'
        '    sys.exit(7)\n',
        encoding='utf-8',
    )
    uv.chmod(0o755)
    if uv_source in ('curl', 'wget'):
        installer = (
            'mkdir -p "$HOME/.local/bin"\n'
            'cp "$UV_TEST_TEMPLATE" "$HOME/.local/bin/uv"\n'
        )
        downloader = tools / uv_source
        downloader.write_text(
            f'#!{sys.executable}\nprint({installer!r})\n', encoding='utf-8')
        downloader.chmod(0o755)
    git = tools / 'git'
    git.write_text('#!/bin/sh\nexit 0\n', encoding='utf-8')
    git.chmod(0o755)
    environment = {
        **os.environ,
        'PATH': str(tools),
        'HOME': str(home),
        'UV_INSTALL_DIR': str(home / '.local' / 'bin'),
        'UV_TEST_LOG': str(log),
        'UV_TEST_FAIL': '1' if fail_install else '0',
        'UV_TEST_TEMPLATE': str(uv),
    }
    bash = shutil.which('bash')
    assert bash is not None

    for _ in range(2):
        result = subprocess.run(
            [bash, str(scripts / 'bootstrap.sh')], cwd=tmp_path,
            env=environment, capture_output=True, text=True, check=False,
        )
        assert result.returncode == (7 if fail_install else 0), result.stderr
        assert ('Bootstrap complete' in result.stdout) is not fail_install
        if not fail_install:
            assert '-m stereoscopia --backend opencv_cpu' in result.stdout

    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert calls.count(['python', 'install', '3.11']) == 2
    assert calls.count(['venv', '--python', '3.11', '.venv']) == (
        0 if existing_venv else 1)
    assert calls.count([
        'pip', 'install', '--python', str(project / '.venv' / 'bin' / 'python'),
        '--editable', f'{project}[all,anycalib]',
    ]) == 2
    if existing_venv:
        assert (project / '.venv' / 'keep').exists()
