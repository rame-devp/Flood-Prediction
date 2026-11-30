@echo off
REM Run backend and frontend together (Windows). Run from the flood_project folder.
start "Backend" cmd /k "cd backend && venv\Scripts\activate && uvicorn main:app --reload --port 8001"
start "Frontend" cmd /k "cd frontend && npm run dev"
