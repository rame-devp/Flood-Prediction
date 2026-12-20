@echo off
rem Double-click to run FloodGuard. First run installs what is missing (needs internet).
setlocal
cd /d "%~dp0"
title FloodGuard - keep this window open

if not exist ".venv\Scripts\python.exe" (
    echo Setting up Python, first run only...
    py -3.12 -m venv .venv || goto failed
)
.venv\Scripts\python.exe -c "import fastapi, uvicorn, tensorflow, lightgbm" 2>nul || (
    echo Installing Python packages, this takes a while...
    .venv\Scripts\python.exe -m pip install -r requirements.txt || goto failed
)
if not exist "frontend\dist\index.html" (
    echo Building the website, first run only...
    pushd frontend
    call npm install || goto failed
    call npm run build || goto failed
    popd
)

echo.
echo FloodGuard is starting at http://127.0.0.1:8000
echo The browser opens by itself. Close this window to stop the site.
echo.
rem open the browser as soon as the server answers
start "" /b powershell -NoProfile -Command "for($i=0;$i -lt 120;$i++){try{Invoke-WebRequest http://127.0.0.1:8000/api/config -UseBasicParsing|Out-Null;Start-Process http://127.0.0.1:8000;break}catch{Start-Sleep 1}}"
.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
echo.
echo The server stopped. If it says the port is in use, FloodGuard is already running.
pause
exit /b

:failed
echo.
echo Setup failed. Read the message above. You need Python 3.12, Node.js and internet.
pause
exit /b 1
