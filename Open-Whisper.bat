@echo off
setlocal
cd /d "%~dp0"
if not exist "%~dp0.venv\Scripts\pythonw.exe" (
    echo Project Python environment is missing: %~dp0.venv
    pause
    exit /b 1
)
"%~dp0.venv\Scripts\pythonw.exe" "%~dp0scripts\gui.py"
if errorlevel 1 (
    echo Whisper GUI could not start. Run .venv\Scripts\python.exe scripts\gui.py to see the error.
    pause
    exit /b 1
)
endlocal
