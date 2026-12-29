@echo off
rem Double-click to run FloodGuard. First run installs what is missing (needs internet).
setlocal
cd /d "%~dp0"
title FloodGuard - keep this window open

if not exist ".venv\Scripts\python.exe" (
    echo Setting up Python, first run only...
    py -3.12 -m venv .venv || goto failed
)
.venv\Scripts\python.exe -c "import fastapi, uvicorn, tensorflow, lightgbm, rasterio" 2>nul || (
    echo Installing Python packages, this takes a while...
    .venv\Scripts\python.exe -m pip install -r requirements.txt || goto failed
)
rem build the site the first time, and again when its source is newer than the last build (after a git pull)
powershell -NoProfile -Command "$d='frontend\dist\index.html'; if(-not(Test-Path $d)){exit 1}; $t=(Get-Item $d).LastWriteTime; if(Get-ChildItem frontend\src,frontend\public,frontend\index.html -Recurse -File|Where-Object{$_.LastWriteTime -gt $t}){exit 1}" || (
    echo Building the website...
    pushd frontend
    if not exist node_modules call npm install
    call npm run build
    popd
)
if not exist "frontend\dist\index.html" goto failed

echo.
echo FloodGuard is starting at http://127.0.0.1:8000
echo The browser opens by itself. Close this window to stop the site.
echo.
echo It watches the rain by itself, and the AI predicts again when rain starts (needs internet).
echo Without internet the site still opens with the last saved forecast.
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
