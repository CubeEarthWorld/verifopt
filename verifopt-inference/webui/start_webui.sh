#!/usr/bin/env bash
# Launch the VerifOpt WebUI on Linux / macOS.
# Usage: ./webui/start_webui.sh [--host 127.0.0.1] [--port 8765] [--no-browser]
set -euo pipefail

HOST="127.0.0.1"
PORT="8765"
NO_BROWSER=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      HOST="${2:?--host requires a value}"
      shift 2
      ;;
    --port)
      PORT="${2:?--port requires a value}"
      shift 2
      ;;
    --no-browser)
      NO_BROWSER=1
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--host 127.0.0.1] [--port 8765] [--no-browser]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PYTHON_BIN=""
for cand in \
  "${REPO_ROOT}/.venv-linux/bin/python" \
  "${REPO_ROOT}/.venv/bin/python" \
  "$(command -v python3 2>/dev/null || true)" \
  "$(command -v python 2>/dev/null || true)"; do
  if [[ -n "$cand" && -x "$cand" ]]; then
    PYTHON_BIN="$cand"
    break
  fi
done

if [[ -z "$PYTHON_BIN" ]]; then
  echo "[VerifOpt WebUI] Error: Python 3.10+ not found." >&2
  exit 1
fi

if ! "$PYTHON_BIN" -c "import fastapi, uvicorn" >/dev/null 2>&1; then
  echo "[VerifOpt WebUI] Missing web dependencies (fastapi, uvicorn)." >&2
  echo "Install with:" >&2
  echo "  uv pip install --python \"$PYTHON_BIN\" -r \"${SCRIPT_DIR}/requirements.txt\"" >&2
  echo "  # or: \"$PYTHON_BIN\" -m pip install -r \"${SCRIPT_DIR}/requirements.txt\"" >&2
  exit 1
fi

BROWSER_HOST="$HOST"
if [[ "$BROWSER_HOST" == "0.0.0.0" || "$BROWSER_HOST" == "::" ]]; then
  BROWSER_HOST="127.0.0.1"
fi
URL="http://${BROWSER_HOST}:${PORT}"

echo "[VerifOpt WebUI] Python: ${PYTHON_BIN}"
echo "[VerifOpt WebUI] Serving at ${URL}"

if [[ "$NO_BROWSER" -eq 0 ]]; then
  if [[ -n "${DISPLAY:-}" || -n "${WAYLAND_DISPLAY:-}" ]] && command -v xdg-open >/dev/null 2>&1; then
    (sleep 1.2 && xdg-open "$URL" >/dev/null 2>&1 || true) &
  elif command -v open >/dev/null 2>&1; then
    (sleep 1.2 && open "$URL" >/dev/null 2>&1 || true) &
  fi
fi

exec "$PYTHON_BIN" "${SCRIPT_DIR}/server.py" --host "$HOST" --port "$PORT"
