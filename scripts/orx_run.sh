#!/usr/bin/env bash
# Fixed run command for every experiment node: `bash scripts/orx_run.sh`.
# The committed configs/run.yaml (and code on the branch) determines the run;
# do not add per-experiment CLI knobs here — vary committed config/code instead.
set -euo pipefail

# Always operate from the repository root regardless of the caller's cwd.
cd "$(dirname "$0")/.."

export PATH="$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
# Keep any JAX compilation cache inside the run directory when possible.
export JAX_ENABLE_X64=0

if ! command -v uv >/dev/null 2>&1; then
  echo "[orx_run] uv not found on PATH; bootstrapping via astral.sh" >&2
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "[orx_run] syncing environment (uv sync)"
uv sync

echo "[orx_run] launching training"
exec uv run --no-sync python -m fluid_rl.scripts.train --config configs/run.yaml
