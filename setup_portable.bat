@echo off
title Setup Portable Environment (Python 3.12) - Cohere Transcribe 2
cd /d "%~dp0"

:: Prevent pip/python from reading global %APPDATA% site-packages on this PC
set PYTHONNOUSERSITE=1
set PYTHONPATH=
set PIP_CONFIG_FILE=NUL

if exist "python" (
    echo Removing incomplete or previous "python\" folder...
    rmdir /s /q "python"
)

echo [1/4] Downloading Windows Embeddable Python 3.12.9 (64-bit)...
mkdir "python"
curl -fL "https://www.python.org/ftp/python/3.12.9/python-3.12.9-embed-amd64.zip" -o "python\python.zip"
if errorlevel 1 (
    echo [ERROR] Failed to download Python 3.12.9. Please check your internet connection.
    pause
    exit /b 1
)
tar -xf "python\python.zip" -C "python"
del "python\python.zip"

echo [2/4] Configuring isolated site-packages in python312._pth...
(
echo python312.zip
echo .
echo Lib\site-packages
echo import site
) > "python\python312._pth"

echo [3/4] Installing pip...
curl -fL "https://bootstrap.pypa.io/get-pip.py" -o "python\get-pip.py"
if errorlevel 1 (
    echo [ERROR] Failed to download get-pip.py.
    pause
    exit /b 1
)
"python\python.exe" -s "python\get-pip.py" --isolated --no-warn-script-location
if errorlevel 1 (
    echo [ERROR] Failed to install pip.
    pause
    exit /b 1
)
del "python\get-pip.py"

echo [4/4] Installing PyTorch (CUDA 12.4 + CPU fallback) and pre-built wheels...
"python\python.exe" -s -m pip install --isolated --no-cache-dir --only-binary=:all: torch torchaudio --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 (
    echo [ERROR] Failed to install PyTorch.
    pause
    exit /b 1
)

"python\python.exe" -s -m pip install --isolated --no-cache-dir --only-binary=:all: "transformers>=5.27.0" "soundfile>=0.12.1" av soxr accelerate scipy fastapi uvicorn python-multipart
if errorlevel 1 (
    echo [ERROR] Failed to install Transformers / Audio / FastAPI packages.
    pause
    exit /b 1
)

echo.
echo ========================================================
echo  Portable Python 3.12 setup completed cleanly!
echo  Run start.bat to launch the server.
echo ========================================================
pause
