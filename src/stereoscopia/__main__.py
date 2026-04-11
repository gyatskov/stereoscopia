import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .app import run
from .backends import BackendUnavailable, backend_classes, get_backend
from .calibration import CalibrationError
from .calibration_cli import (CalibrationCancelled, add_arguments,
                              run_from_args)
from .config import backend_name, load_config


def _resolve_backend(cfg: dict[str, Any], override: str | None) -> str:
    if override:
        provider = get_backend(override)
        if not provider.is_available():
            raise BackendUnavailable(provider.unavailable_reason())
        return override

    ordered_backends = dict.fromkeys((
        backend_name(cfg), 'metal', 'pytorch_s2m2', 'pytorch_cuda',
        'opencv_gpu', 'opencv_cpu'))
    for candidate in ordered_backends:
        try:
            provider = get_backend(candidate)
        except BackendUnavailable:
            continue
        if provider.is_available():
            return candidate
    raise BackendUnavailable('no available backends found')


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='stereoscopia',
        description='Stereo depth estimation pipeline for ELP stereo cameras')
    parser.add_argument('--config', default='config.json',
                        help=('path to the configuration file '
                              '(watched for changes)'))
    parser.add_argument('--backend', default=None,
                        help='override the backend from the config file')
    parser.add_argument('--list-backends', action='store_true',
                        help='list backends and exit')
    subparsers = parser.add_subparsers(dest='command')
    calibrate = subparsers.add_parser(
        'calibrate',
        help='capture a live stereo calibration into a candidate config')
    add_arguments(calibrate)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)

    if args.list_backends:
        for backend in backend_classes():
            if backend.is_available():
                compute = 'available'
            else:
                compute = f'unavailable: {backend.unavailable_reason()}'
            presentation, reason = backend.presentation_status()
            if reason:
                presentation = f'{presentation}: {reason}'
            print(f'{backend.name:<12} compute={compute} '
                  f'presentation={presentation}')
        return 0

    try:
        cfg = load_config(args.config)
    except (OSError, json.JSONDecodeError) as exc:
        print(f'error: could not load {args.config}: {exc}', file=sys.stderr)
        return 2

    if 'calibration' not in cfg:
        config_path = Path(args.config)
        calibration_path = config_path.with_name('calibration.json')
        if calibration_path.is_file():
            try:
                cfg['calibration'] = load_config(calibration_path)
            except (OSError, json.JSONDecodeError) as exc:
                print(
                    f'error: could not load {calibration_path}: {exc}',
                    file=sys.stderr)
                return 2

    if args.command == 'calibrate':
        try:
            run_from_args(cfg, args)
        except CalibrationCancelled as exc:
            print(f'calibration cancelled: {exc}; no config written',
                  file=sys.stderr)
            return 130
        except (CalibrationError, OSError, ValueError) as exc:
            print(f'error: {exc}', file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            return 130
        return 0

    try:
        name = _resolve_backend(cfg, args.backend)
    except (BackendUnavailable, ValueError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1

    try:
        return run(cfg, name, config_path=args.config,
                   backend_resolver=lambda updated: _resolve_backend(
                       updated, args.backend))
    except (BackendUnavailable, ValueError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
