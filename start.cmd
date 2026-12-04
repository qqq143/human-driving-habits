@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Python environment not found. Follow the installation steps in README.md.
    pause
    exit /b 1
)
echo Starting DriveDNA at http://127.0.0.1:8501
echo Keep this window open. Press Ctrl+C to stop the server.
".venv\Scripts\python.exe" -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501
if errorlevel 1 (
    echo Startup failed. Check the error above or see README.md.
    pause
    exit /b 1
)
