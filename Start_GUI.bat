@echo off
title Plane Detection - Hit-or-Miss Transform
cd /d "%~dp0"

REM ---- 1. Find Python ------------------------------------------------
set PY=python
where python >nul 2>nul || set PY=py
where %PY% >nul 2>nul || (
    echo Python is not installed.
    echo Install it from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH" during installation.
    pause
    exit /b 1
)

REM ---- 2. Install the libraries the first time --------------------------
%PY% -c "import cv2, numpy, skimage, matplotlib, tkinter" >nul 2>nul || (
    echo Installing required libraries, please wait - this happens only once...
    %PY% -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo Installation failed. Check your internet connection and try again.
        pause
        exit /b 1
    )
)

REM ---- 3. Start the GUI ------------------------------------------------
echo Starting the Plane Detector...
%PY% gui.py
if errorlevel 1 pause
