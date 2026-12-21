@echo off
setlocal
"%~dp0.venv\Scripts\python.exe" -u "%~dp0transcribe.py" %*
set "RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %RESULT%
