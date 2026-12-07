@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" app.py %*
) else if exist "%USERPROFILE%\anaconda3\envs\Data\python.exe" (
  "%USERPROFILE%\anaconda3\envs\Data\python.exe" app.py %*
) else (
  py -3.10 app.py %*
)
if errorlevel 1 pause
