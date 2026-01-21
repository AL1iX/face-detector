@echo off
echo ========================================
echo Face Detector - Installation Script
echo ========================================
echo.

REM Check Python version
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found! Please install Python 3.8 or higher.
    pause
    exit /b 1
)

echo [1/2] Upgrading pip...
python -m pip install --upgrade pip

echo.
echo [2/2] Installing dependencies (all via pip, no compilation)...
python -m pip install -r requirements.txt

if errorlevel 1 (
    echo.
    echo ERROR: Installation failed!
    echo.
    echo Troubleshooting:
    echo 1. Make sure you have internet connection
    echo 2. Try: python -m pip install --upgrade pip
    echo 3. Try installing packages manually:
    echo    pip install opencv-python numpy Pillow pyyaml
    echo    pip install mediapipe insightface onnxruntime
    pause
    exit /b 1
)

echo.
echo ========================================
echo Installation completed successfully!
echo ========================================
echo.
echo You can now run the application with:
echo   python main.py
echo.
echo Note: On first run, InsightFace will download models.
echo This happens automatically and only once.
echo.
pause
