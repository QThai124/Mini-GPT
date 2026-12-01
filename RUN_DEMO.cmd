@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Run setup_cpu.ps1 first to prepare Python and dependencies.
  pause
  exit /b 1
)
if not exist "artifacts\models\gpt-large-v2\bundle.json" (
  echo Model files are missing. Read START_HERE.md for the release bundle or export instructions.
  pause
  exit /b 1
)
start "Mini-GPT" ".venv\Scripts\pythonw.exe" -m scripts.demo_gui
