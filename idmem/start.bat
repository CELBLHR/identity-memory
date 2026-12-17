@echo off
setlocal
set PY=F:\miniconda3\envs\ai-eval-platform\python.exe
cd /d "%~dp0"

echo Starting idmem (8900) and file server (8911)...
start "idmem" "%PY%" -m idmem
start "idmem-files" "%PY%" -m http.server 8911 --bind 127.0.0.1 --directory "%~dp0artifacts"

timeout /t 4 >nul
start "" http://127.0.0.1:8900
echo.
echo idmem     : http://127.0.0.1:8900
echo artifacts : http://127.0.0.1:8911
echo Close the two black windows to stop.
