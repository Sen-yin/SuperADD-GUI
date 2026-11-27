@echo off
REM Launch the SuperADD GUI with the project venv (no need to activate it).
setlocal
cd /d "%~dp0"
".\.venv\Scripts\python.exe" main.py %*
endlocal
