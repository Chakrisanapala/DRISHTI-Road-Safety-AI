@echo off
setlocal enabledelayedexpansion
echo ====================================================
echo   DRISHTI - Setup (Windows 11 CPU-First)
echo ====================================================

cd /d "%~dp0"

if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo Created .env from .env.example
)

echo [1/4] Setting up Python isolated virtual environment...
if not exist "backend\.venv\Scripts\python.exe" (
    where uv >nul 2>nul
    if %errorlevel%==0 (
        uv venv backend\.venv --python 3.11
    ) else (
        py -3.11 -m venv backend\.venv 2>nul || py -3.12 -m venv backend\.venv 2>nul || python -m venv backend\.venv
    )
)

echo [2/4] Installing CPU-first Python dependencies...
where uv >nul 2>nul
if %errorlevel%==0 (
    uv pip install --python backend\.venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cpu torch torchvision
    uv pip install --python backend\.venv\Scripts\python.exe -r backend\requirements.txt
) else (
    backend\.venv\Scripts\python.exe -m pip install --upgrade pip
    backend\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
    backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
)

echo [3/4] Downloading YOLO11n weights and seeding synthetic scenarios...
backend\.venv\Scripts\python.exe scripts\fetch_models.py --export-onnx

echo [4/4] Installing Frontend Node dependencies...
pushd frontend
call npm install
popd

echo.
echo Setup complete! Run start.bat to launch DRISHTI.
endlocal
