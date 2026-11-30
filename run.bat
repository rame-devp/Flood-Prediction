@echo off
rem ============================================================
rem  FloodGuard - start a research dashboard
rem    run.bat          Streamlit research dashboard (the proposal's dashboard)
rem    run.bat react    React / FastAPI site at http://127.0.0.1:8000
rem    run.bat dev      React site plus the Vite dev server on :5173
rem ============================================================
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [run.bat] .venv is missing. Setup first:
    echo     py -3.12 -m venv .venv
    echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

if "%1"=="" goto streamlit
if "%1"=="streamlit" goto streamlit
goto react

:streamlit
.venv\Scripts\python.exe -m streamlit run app.py
goto end

:react
if not exist "frontend\dist\index.html" (
    echo [run.bat] frontend\dist is missing. Build the front end first:
    echo     cd frontend ^&^& npm install ^&^& npm run build
    pause
    exit /b 1
)

if "%1"=="dev" (
    start "FloodGuard - Vite dev server" cmd /k "cd frontend && npm run dev"
)

start "FloodGuard - backend (port 8000)" cmd /k ".venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000"

rem `ping` as a sleep: `timeout` needs an interactive console.
ping -n 5 127.0.0.1 >nul
start "" http://127.0.0.1:8000
echo FloodGuard is running at http://127.0.0.1:8000 (close the backend window to stop it).

:end
endlocal
