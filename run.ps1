# Launch the SuperADD GUI with the project venv (no need to activate it).
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot
& ".\.venv\Scripts\python.exe" main.py @args
