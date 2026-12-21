@echo off
setlocal
"%~dp0.venv\Scripts\python.exe" -u "%~dp0transcribe.py" --language id %*
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%
