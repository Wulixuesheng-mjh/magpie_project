@echo off
setlocal
cd /d "%~dp0"
set "PY=..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -c "import socket; socket.create_connection(('127.0.0.1',18792),1)" 2>nul
if errorlevel 1 start "Semantic Router" "%PY%" -B -X utf8 server.py
"%PY%" -c "import socket; socket.create_connection(('127.0.0.1',28120),1)" 2>nul
if errorlevel 1 if defined MAGPIE_SSH_TARGET start "Model SSH" /D "%~dp0" cmd.exe /k tunnel.cmd
timeout /t 1 /nobreak >nul
start "" "http://127.0.0.1:18792/"
