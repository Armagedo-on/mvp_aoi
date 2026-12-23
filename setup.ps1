$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (!(Test-Path .venv\Scripts\python.exe)) {
    py -3.12 -m venv .venv
    if ($LASTEXITCODE) { throw 'Python 3.12 x64 required' }
}
function Invoke-ProjectPython {
    & .\.venv\Scripts\python.exe @args
    if ($LASTEXITCODE) { throw 'Setup failed' }
}
Invoke-ProjectPython -c "import sys; sys.exit(0 if sys.version_info[:2]==(3,12) and sys.maxsize>2**32 else 1)"
Invoke-ProjectPython -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
Invoke-ProjectPython -m pip install -r requirements.txt
Invoke-ProjectPython -m pip check
Invoke-ProjectPython -m scripts.check_environment
Invoke-ProjectPython -m scripts.download_assets
Invoke-ProjectPython -m scripts.download_v2
Invoke-ProjectPython -m scripts.download_v3
Invoke-ProjectPython check_pc.py
