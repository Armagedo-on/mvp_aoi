@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" check_pc.py
) else (
  where py >nul 2>nul
  if errorlevel 1 (python check_pc.py) else (py -3 check_pc.py)
)
pause
