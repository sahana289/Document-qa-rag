@echo off
setlocal
cd /d "%~dp0"
title Document QA Launcher

set "PY="
if exist ".venv\Scripts\python.exe" set "PY=%CD%\.venv\Scripts\python.exe"
if not defined PY (
  where python >nul 2>nul
  if not errorlevel 1 set "PY=python"
)
if not defined PY (
  echo Python was not found. Install Python 3.10+ and see README.md.
  pause
  exit /b 1
)

echo Starting Document QA server...
echo The first launch loads the AI embedding model and can take ~30 seconds.
echo.

rem If a server is already running, just open the browser (no duplicate process).
"%PY%" server.py --check >nul 2>nul
if not errorlevel 1 goto OPEN

set "PYW=%PY:python.exe=pythonw.exe%"
if not exist "%PYW%" set "PYW=pythonw"
start "" "%PYW%" "%CD%\server.py"

for /L %%i in (1,1,90) do (
  "%PY%" server.py --check >nul 2>nul
  if not errorlevel 1 goto OPEN
  ping -n 2 127.0.0.1 >nul
)

echo.
echo Server did not start. Try running "python server.py" to see the error.
pause
exit /b 1

:OPEN
echo Server is ready. Opening http://localhost:8502 ...
start "" "http://localhost:8502"
ping -n 3 127.0.0.1 >nul
