@echo off
setlocal
cd /d "%~dp0"

if not exist ".server.pid" (
  echo No background server is running.
  pause
  exit /b 0
)

set /p PID=<".server.pid"
taskkill /PID %PID% /F >nul 2>nul
del ".server.pid" >nul 2>nul
echo Background server stopped.
ping -n 2 127.0.0.1 >nul
