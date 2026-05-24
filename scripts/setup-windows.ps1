# Setup Python venv on Windows when `python`/`pip` are not on PATH.
# Use the `py` launcher (Python 3.10+). Run from repo root:
#   powershell -ExecutionPolicy Bypass -File scripts/setup-windows.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot | Split-Path -Parent | ForEach-Object { Set-Location $_ }

if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    Write-Error "Python launcher 'py' not found. Install from https://www.python.org/downloads/"
}

py -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install python-dotenv "pydantic[email,timezone]" pydantic-settings pandas scikit-learn numpy requests
& .\.venv\Scripts\python.exe -m pip install -e .

if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
    Write-Host "Created .env from .env.example — set FLR_CHALLENGE_API_KEY before scoring."
}

Write-Host ""
Write-Host "Done. Activate and run:"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host "  python skills/challenge-score/scripts/check_score.py"
Write-Host ""
Write-Host "Git Bash:"
Write-Host "  source .venv/Scripts/activate"
Write-Host "  python skills/challenge-score/scripts/check_score.py"
