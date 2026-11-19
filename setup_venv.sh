#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV_PATH="${PROJECT_ROOT}/.venv"

if [[ -n "${PYTHON:-}" ]]; then
    PYTHON_BIN="${PYTHON}"
else
    PYTHON_BIN=""
    for candidate in python3.11 python3.10 python3.9 python3.8 python3; do
        if command -v "${candidate}" >/dev/null 2>&1; then
            PYTHON_BIN="$(command -v "${candidate}")"
            break
        fi
    done
fi

if [[ -z "${PYTHON_BIN}" ]] || ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "No Python interpreter found. Install Python 3.8 through 3.11 or set PYTHON=/path/to/python." >&2
    exit 1
fi

"${PYTHON_BIN}" -c 'import sys; sys.exit(0 if (3, 8) <= sys.version_info[:2] < (3, 12) else 1)' || {
    echo "${PYTHON_BIN} must be Python >=3.8 and <3.12." >&2
    exit 1
}

echo "Creating environment with $(${PYTHON_BIN} --version) at ${VENV_PATH}"
"${PYTHON_BIN}" -m venv "${VENV_PATH}"
"${VENV_PATH}/bin/python" -m pip install --upgrade pip
"${VENV_PATH}/bin/python" -m pip install --editable "${PROJECT_ROOT}"

echo "Environment ready. Activate it with: source \"${VENV_PATH}/bin/activate\""
