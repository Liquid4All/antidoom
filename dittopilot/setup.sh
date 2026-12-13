#!/usr/bin/env bash
set -euo pipefail
# GPU dependencies are installed inside the matched ROCm container by the task.
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --no-deps -e .
uv pip install --python .venv/bin/python pyyaml pyarrow jinja2
