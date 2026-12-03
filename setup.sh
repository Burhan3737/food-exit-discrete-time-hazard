#!/usr/bin/env bash
# macOS / Linux setup: creates .venv with Python 3.12 and installs the pinned packages.
# Run from the repo root:   bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3.12}
command -v "$PY" >/dev/null 2>&1 || PY=python3
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 12), f"Python 3.12 required, found {sys.version}"'

[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c "import pandas, geopandas, scipy, statsmodels; print('OK  pandas', pandas.__version__, '| geopandas', geopandas.__version__)"
echo
echo "Next:  .venv/bin/python run_pipeline.py"
