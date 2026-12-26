@echo off
setlocal
cd /d "%~dp0"

if not exist "backend\.venv\Scripts\python.exe" (
    echo Virtual environment not found. Run setup.bat first.
    exit /b 1
)

echo Starting DRISHTI Backend (http://127.0.0.1:8000) and Frontend (http://127.0.0.1:5173)...
start "DRISHTI Backend" cmd /k "cd /d "%~dp0backend" && .venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000"
timeout /t 3 /nobreak >nul
start "DRISHTI Frontend" cmd /k "cd /d "%~dp0frontend" && npm run dev"

echo.
echo Backend Swagger API Docs: http://127.0.0.1:8000/docs
echo Frontend Dashboard UI:    http://127.0.0.1:5173
endlocal
