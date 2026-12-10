#!/usr/bin/env bash
# Launch the audit tool, creating its isolated virtualenv on first run.
set -euo pipefail
TOOL_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$TOOL_DIR/../.." && pwd)"

VENV="$REPO_ROOT/.venv"
PORT="${PORT:-8000}"

if [ ! -x "$VENV/bin/python" ]; then
  echo "Creating $VENV ..."
  python3 -m venv "$VENV"
fi

if ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
  "$VENV/bin/python" -m ensurepip --upgrade
fi

"$VENV/bin/python" -m pip install --quiet -r "$TOOL_DIR/requirements.txt"
"$VENV/bin/python" -m pip install --quiet --no-deps -e "$REPO_ROOT"

cd "$REPO_ROOT"
echo "Audit tool on http://127.0.0.1:$PORT"
exec "$VENV/bin/uvicorn" backend.main:app --app-dir "$TOOL_DIR" --host 127.0.0.1 --port "$PORT" "$@"
