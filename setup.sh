#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

SKIP_HEALTH=0
if [ "${1:-}" = "--no-health" ]; then
  SKIP_HEALTH=1
fi

echo "=== Agentic HALO Setup ==="

# 1. Lightweight Python virtual environment
if [ ! -x "$ROOT/.venv/bin/modal" ]; then
  echo "[1/4] Creating .venv and installing requirements..."
  python3 -m venv "$ROOT/.venv"
  "$ROOT/.venv/bin/pip" install -q --upgrade pip
  "$ROOT/.venv/bin/pip" install -q -r "$ROOT/requirements.txt"
else
  echo "[1/4] .venv with modal already installed."
fi

# 2. Modal authentication (free $30/mo personal credits)
if ! "$ROOT/.venv/bin/modal" profile current >/dev/null 2>&1; then
  echo "[2/4] Modal is not authenticated yet."
  echo "      Opening Modal's 1-click browser login (includes \$30/mo free GPU credits)..."
  "$ROOT/.venv/bin/modal" setup
else
  PROFILE="$("$ROOT/.venv/bin/modal" profile current | tr -d '\r\n')"
  echo "[2/4] Modal authenticated (profile: $PROFILE)."
fi

# 3. Deploy pre-quantized FP8 OLMo-2-32B + T4 ScorerWorker (skips quantization!)
echo "[3/4] Deploying halo_engine/modal_server.py to Modal..."
"$ROOT/.venv/bin/modal" deploy "$ROOT/halo_engine/modal_server.py"

# 4. Optional live health check (first boot caches 31 GB FP8 weights on your Modal Volume in ~60-90s)
if [ "$SKIP_HEALTH" -eq 0 ]; then
  echo "[4/4] Running ./halo health (first-ever boot caches 31 GB weights on Modal in ~60-90s)..."
  "$ROOT/halo" health
else
  echo "[4/4] Skipping ./halo health (--no-health)."
fi

echo ""
echo "Ready! Open your coding agent (Claude Code, Antigravity, Cursor, or Codex) and say:"
echo "  \"Use the halo-writer skill to rewrite my_essay.txt\""
