@echo off
rem Double-click this. The first time it sets everything up, after that it just opens the app.
title Denoise Trainer
cd /d "%~dp0"
if not exist "setup.ps1" (
  echo Please unpack the whole ZIP file first: right-click it and choose "Extract All".
  pause
  exit /b 1
)
rem setup.ps1 leaves a copy of requirements.txt in .venv when it is done, so an update of the app is noticed here
(".venv\Scripts\python.exe" -c "" && fc /b "requirements.txt" ".venv\ready.txt") >nul 2>nul || powershell -NoProfile -ExecutionPolicy Bypass -File "setup.ps1" || (
  echo.
  pause
  exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m denoise_trainer
