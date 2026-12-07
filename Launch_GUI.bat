@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  python gui.py
) else (
  py -3 gui.py
)
if errorlevel 1 pause
