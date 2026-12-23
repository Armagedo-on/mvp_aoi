@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || goto failed
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import sys; sys.exit(0 if sys.version_info[:2]==(3,12) and sys.maxsize>2**32 else 1)" || goto failed
"%PY%" -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu || goto failed
"%PY%" -m pip install -r requirements.txt || goto failed
"%PY%" -m scripts.download_assets || goto failed
"%PY%" -m scripts.download_v2 || goto failed
"%PY%" -m scripts.download_v3 || goto failed
"%PY%" check_pc.py || goto failed
echo Ready. Double-click run_windows.cmd
pause
exit /b 0
:failed
echo Setup failed. Check Python 3.12 x64, Python Launcher and network. Run check_pc.cmd.
pause
exit /b 1
