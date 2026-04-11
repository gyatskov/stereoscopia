#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$PROJECT_ROOT"

if ! command -v git >/dev/null 2>&1; then
    printf '%s\n' 'Git is required for the S2M2 and AnyCalib dependencies. Install Git and rerun.' >&2
    exit 1
fi

find_uv() {
    command -v uv 2>/dev/null || {
        local candidate
        for candidate in "${UV_INSTALL_DIR:-$HOME/.local/bin}/uv" "$HOME/.cargo/bin/uv"; do
            if [[ -x "$candidate" ]]; then
                printf '%s\n' "$candidate"
                return 0
            fi
        done
        return 1
    }
}

if ! UV="$(find_uv)"; then
    if command -v curl >/dev/null 2>&1; then
        curl --proto '=https' --tlsv1.2 -fsSL https://astral.sh/uv/install.sh | sh
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- https://astral.sh/uv/install.sh | sh
    else
        printf '%s\n' 'Install curl or wget, then rerun this script to install uv.' >&2
        exit 1
    fi
    UV="$(find_uv)"
fi

"$UV" python install 3.11
if [[ ! -d .venv ]]; then
    "$UV" venv --python 3.11 .venv
fi
"$UV" pip install --python "$PROJECT_ROOT/.venv/bin/python" --editable "$PROJECT_ROOT[all,anycalib]"

printf '\n%s\n' 'Bootstrap complete. From the project directory, run:' \
    '  .venv/bin/python -m stereoscopia --backend opencv_cpu' \
    '  .venv/bin/python -m stereoscopia calibrate checkerboard --columns 9 --rows 6 --square-size 0.025' \
    '  .venv/bin/python -m stereoscopia calibrate anycalib --columns 9 --rows 6 --square-size 0.025'
