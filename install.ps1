# Novium RAG Dataset Compiler - one-line installer (Windows)
# Usage: powershell -ExecutionPolicy Bypass -File install.ps1
$ErrorActionPreference = "Stop"
$Repo = "https://github.com/Invarisum/Novium-RAG-Dataset-compiler.git"
$Dest = if ($env:NOVIUM_RAG_HOME) { $env:NOVIUM_RAG_HOME } else { Join-Path $HOME ".novium\rag-compiler" }

if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw "git required" }
if (-not (Get-Command python -ErrorAction SilentlyContinue) -and -not (Get-Command python3 -ErrorAction SilentlyContinue)) { throw "python >=3.10 required" }

if (-not (Test-Path (Join-Path $Dest ".git"))) {
  git clone --depth 1 $Repo $Dest
}
Set-Location $Dest
git pull --ff-only 2>$null | Out-Null

py -3 -m pip install -r requirements.txt
Write-Host "Novium RAG Dataset Compiler installed at $Dest"
Write-Host "Run: py -3 cli.py --help   (or: nupm x dataset-compiler --help)"
