@echo off
title Cohere Transcribe 2 (Portable - Nano Default + 2B Switch)
cd /d "%~dp0"

:: Isolate completely from any global/user Python packages on the host PC
set PYTHONNOUSERSITE=1
set PYTHONPATH=
set PYTHONUNBUFFERED=1
set HF_HOME=%~dp0models
set TORCH_HOME=%~dp0models\torch
set HF_HUB_DISABLE_TELEMETRY=1

:: Keep Nano as the primary default model unless overridden
if "%COHERE_DEFAULT_MODEL%"=="" set COHERE_DEFAULT_MODEL=CohereLabs/cohere-transcribe-2.0-nano
if not "%~1"=="" set COHERE_DEFAULT_MODEL=%~1

:: Optional: allow online web origins (e.g. GitHub Pages) to call this local API via CORS
:: Origin only (no path or trailing slash); comma-separate multiple origins.
:: set "COHERE_CORS_ORIGINS=https://yourname.github.io"

echo ========================================================
echo  Cohere Transcribe 2 - Portable Local Server
echo  Main Model  : %COHERE_DEFAULT_MODEL%
echo  Python      : %~dp0python\python.exe
echo  Model Cache : %HF_HOME%
echo  Web UI      : http://127.0.0.1:8000
echo  API Sample  : http://127.0.0.1:8000/sample
echo  API v2      : http://127.0.0.1:8000/v2/audio/transcriptions
echo ========================================================
echo.

if not exist "%~dp0python\python.exe" (
    echo [ERROR] Folder "python\" was not found! Please run setup_portable.bat first.
    pause
    exit /b 1
)

echo Starting server... Cold boot loads PyTorch/CUDA DLLs and model weights (10-30s is normal).
echo.

:: Run FastAPI server with -u (unbuffered stdout) so startup steps print immediately
"%~dp0python\python.exe" -s -u -m uvicorn server:app --host 127.0.0.1 --port 8000

pause
