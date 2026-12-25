@echo off
setlocal
cd /d "%~dp0"

set "PYW="
if exist ".venv\Scripts\pythonw.exe" set "PYW=%CD%\.venv\Scripts\pythonw.exe"
if not defined PYW (
  where pythonw >nul 2>nul
  if not errorlevel 1 set "PYW=pythonw"
)
if not defined PYW (
  echo Python was not found. Install Python 3.10+ and run the setup in README.md first.
  pause
  exit /b 1
)

start "" "%PYW%" "%CD%\server.py"
ping -n 4 127.0.0.1 >nul
start "" "http://localhost:8502"
