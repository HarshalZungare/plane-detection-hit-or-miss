@echo off
title Plane Detection - generate all results
cd /d "%~dp0"
set PY=python
where python >nul 2>nul || set PY=py
%PY% -c "import cv2, numpy, skimage, matplotlib" >nul 2>nul || %PY% -m pip install -r requirements.txt
%PY% run_all.py
echo.
echo All figures and sweep.csv are in the "results" folder.
pause
