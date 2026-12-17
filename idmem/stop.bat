@echo off
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8900" ^| findstr "LISTENING"') do taskkill /f /pid %%a >nul 2>&1
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8911" ^| findstr "LISTENING"') do taskkill /f /pid %%a >nul 2>&1
echo stopped.
