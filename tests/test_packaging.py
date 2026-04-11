from __future__ import annotations

from pathlib import Path

import pytest
from packaging.requirements import Requirement

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
    import tomli as tomllib  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[1]

BACKEND_EXTRAS = {
    'cuda': {
        'torch',
        'cuda-bindings',
        'glfw',
        'pyopengl',
    },
    'metal': {
        'pyobjc-core',
        'pyobjc-framework-cocoa',
        'pyobjc-framework-metal',
        'pyobjc-framework-metalkit',
    },
    'pytorch_s2m2': {
        'torch',
        's2m2',
        'cuda-bindings',
        'glfw',
        'pyopengl',
    },
    'presentation': {
        'cuda-bindings',
        'glfw',
        'pyopengl',
        'pyobjc-core',
        'pyobjc-framework-cocoa',
        'pyobjc-framework-metal',
        'pyobjc-framework-metalkit',
    },
}


def _extras() -> dict[str, list[str]]:
    with (ROOT / 'pyproject.toml').open('rb') as stream:
        project = tomllib.load(stream)['project']
    return project['optional-dependencies']


def _names(items: list[str]) -> set[str]:
    return {Requirement(item).name.lower() for item in items}


@pytest.mark.parametrize('extra,required', sorted(BACKEND_EXTRAS.items()))
def test_backend_extras_include_compute_and_presentation(
        extra: str, required: set[str]) -> None:
    extras = _extras()

    assert extra in extras
    assert required <= _names(extras[extra])


def test_all_extra_covers_each_optional_closure() -> None:
    extras = _extras()
    all_names = _names(extras['all'])

    for extra in BACKEND_EXTRAS:
        assert _names(extras[extra]) <= all_names


def test_platform_markers_match_native_presentation_dependencies() -> None:
    extras = _extras()

    for extra in ('metal', 'presentation'):
        for item in extras[extra]:
            requirement = Requirement(item)
            if requirement.name.lower().startswith('pyobjc-'):
                assert requirement.marker is not None
                assert not requirement.marker.evaluate(
                    {'sys_platform': 'win32'})
                assert requirement.marker.evaluate(
                    {'sys_platform': 'darwin'})

    for extra in ('pytorch_s2m2', 'presentation'):
        requirement = next(
            Requirement(item) for item in extras[extra]
            if Requirement(item).name.lower() == 'cuda-bindings')
        assert requirement.marker is not None
        assert not requirement.marker.evaluate({'sys_platform': 'darwin'})


def test_readme_documents_install_extras() -> None:
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')

    for extra in ('cuda', 'metal', 'pytorch_s2m2', 'presentation', 'all'):
        assert f'.[{extra}]' in readme
