#!/usr/bin/env bash
# Run backend and frontend together (Mac / Linux). Press Ctrl+C to stop both.
(trap 'kill 0' SIGINT
  (cd backend && source venv/bin/activate && uvicorn main:app --reload --port 8001) &
  (cd frontend && npm run dev) &
  wait)
