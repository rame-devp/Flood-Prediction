#!/usr/bin/env sh
# FloodGuard - macOS / Linux launcher (NFR-09).
#   ./run.sh            Streamlit research dashboard (proposal dashboard)
#   ./run.sh react      React + FastAPI site at http://127.0.0.1:8000
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
if [ ! -x "$PY" ]; then
  echo "Create the environment first:"
  echo "  python3.12 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt"
  exit 1
fi
if [ "$1" = "react" ]; then
  [ -f frontend/dist/index.html ] || { echo "Build the front end first: cd frontend && npm install && npm run build"; exit 1; }
  exec "$PY" -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
fi
exec "$PY" -m streamlit run app.py
