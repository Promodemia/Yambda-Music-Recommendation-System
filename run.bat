@echo off
setlocal
cd /d "%~sdp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
  echo Missing Python environment. See README.md.
  goto failed
)
".venv\Scripts\python.exe" -u launch.py %*
if errorlevel 1 goto failed
echo Done.
exit /b 0
:failed
echo Run failed. See the error above.
if "%~1"=="" pause
exit /b 1
