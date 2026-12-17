@echo off
title Download Cohere Transcribe 2.0 (2B) - Portable Cache
cd /d "%~dp0"

:: Isolate from global Python packages and force online download into portable cache
set PYTHONNOUSERSITE=1
set PYTHONPATH=
set PYTHONUNBUFFERED=1
set HF_HOME=%~dp0models
set TORCH_HOME=%~dp0models\torch
set HF_HUB_OFFLINE=0
set TRANSFORMERS_OFFLINE=0
set HF_HUB_DISABLE_TELEMETRY=1

echo ========================================================
echo  Download Cohere Transcribe 2.0 (2B Model - ~4.3 GB)
echo  Target Cache : %HF_HOME%
echo ========================================================
echo.

if not exist "%~dp0python\python.exe" (
    echo [ERROR] Folder "python\" was not found! Please run setup_portable.bat first.
    pause
    exit /b 1
)

"%~dp0python\python.exe" -s -u -c "from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor; model_id='CohereLabs/cohere-transcribe-2.0'; print('Downloading processor for', model_id); AutoProcessor.from_pretrained(model_id); print('Downloading 2B model weights (~4.3 GB) for', model_id); AutoModelForSpeechSeq2Seq.from_pretrained(model_id); print('Done! The 2B model is ready for offline and online use.')"
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to download CohereLabs/cohere-transcribe-2.0. Please check your internet connection.
    pause
    exit /b 1
)

echo.
echo ========================================================
echo  Cohere Transcribe 2.0 (2B) downloaded successfully!
echo  Select model 2.0 in the Web UI or run: start.bat 2b
echo ========================================================
pause
