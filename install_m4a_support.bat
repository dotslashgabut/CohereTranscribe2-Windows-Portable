@echo off
title Install M4A / MP3 / AAC Audio Support (PyAV)
cd /d "%~dp0"

:: Isolate from global Python packages
set PYTHONNOUSERSITE=1
set PYTHONPATH=
set PIP_CONFIG_FILE=NUL

echo ========================================================
echo  Installing PyAV (Bundled FFmpeg) for .M4A / .MP3 / .AAC
echo  Target Python : %~dp0python\python.exe
echo ========================================================
echo.

if not exist "%~dp0python\python.exe" (
    echo [ERROR] Folder "python\" was not found! Please run setup_portable.bat first.
    pause
    exit /b 1
)

"%~dp0python\python.exe" -s -m pip install --isolated --no-cache-dir --only-binary=:all: av
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to install PyAV (av). Please check your internet connection.
    pause
    exit /b 1
)

echo.
echo ========================================================
echo  Done! .M4A, .MP4, .AAC, .MP3, .OGG, and .WEBM are ready.
echo ========================================================
pause
