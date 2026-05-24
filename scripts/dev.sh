#!/usr/bin/env bash
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)

trap 'kill 0' EXIT

# Source .env if present so ANTHROPIC_API_KEY is available
if [ -f "$REPO/.env" ]; then
  set -a
  source "$REPO/.env"
  set +a
fi

(cd "$REPO/backend" && uv run uvicorn app.main:app --reload --port 8000) &
(cd "$REPO/frontend" && npm run dev) &
wait
