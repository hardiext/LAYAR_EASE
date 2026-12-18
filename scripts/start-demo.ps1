<#
.SYNOPSIS
    Jalankan demo lokal LAYAR (API FastAPI + Web Next.js) dalam satu perintah PowerShell.
.DESCRIPTION
    Memastikan artefak model dan hasil evaluasi tersedia (atau memberi petunjuk singkat),
    lalu menyalakan FastAPI di http://127.0.0.1:8000 dan Next.js di http://localhost:3000.
    Tekan Ctrl+C untuk menghentikan kedua proses.
#>

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir

$PythonExe = Join-Path $RootDir ".venv\Scripts\python.exe"
$UvicornExe = Join-Path $RootDir ".venv\Scripts\uvicorn.exe"

if (-not (Test-Path $UvicornExe)) {
    Write-Error "Virtual environment .venv belum siap. Jalankan setup di README.md terlebih dahulu."
}

if (-not (Test-Path (Join-Path $RootDir "ml\artifacts\manifest.json"))) {
    Write-Host "[LAYAR] Artefak model belum ditemukan. Melatih model demo EASE dari MovieLens 100K..." -ForegroundColor Yellow
    & $PythonExe -m ml.train
}

if (-not (Test-Path (Join-Path $RootDir "hasil\ringkasan.json"))) {
    Write-Host "[LAYAR] Hasil evaluasi belum ditemukan. Menjalankan evaluasi 5-fold..." -ForegroundColor Yellow
    & $PythonExe -m ml.evaluate
}

Write-Host "[LAYAR] Menyalakan API FastAPI di http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$ApiProc = Start-Process -FilePath $UvicornExe -ArgumentList "apps.api.main:app --host 127.0.0.1 --port 8000" -WorkingDirectory $RootDir -NoNewWindow -PassThru

try {
    Start-Sleep -Seconds 2
    Write-Host "[LAYAR] Menyalakan Web Next.js di http://localhost:3000 ..." -ForegroundColor Cyan
    Write-Host "[LAYAR] Tekan Ctrl+C untuk menghentikan API dan Web." -ForegroundColor Green
    & pnpm --dir (Join-Path $RootDir "apps\web") run dev
}
finally {
    if ($ApiProc -and -not $ApiProc.HasExited) {
        Write-Host "`n[LAYAR] Menghentikan API FastAPI (PID $($ApiProc.Id))..." -ForegroundColor Yellow
        Stop-Process -Id $ApiProc.Id -Force -ErrorAction SilentlyContinue
    }
}
