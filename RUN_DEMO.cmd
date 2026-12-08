@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Run setup_cpu.ps1 first to prepare Python and dependencies.
  pause
  exit /b 1
)
set "HAS_MODEL="
for /d %%D in ("artifacts\models\*") do if exist "%%D\bundle.json" set "HAS_MODEL=1"
if not defined HAS_MODEL (
  echo Model files are missing. Read START_HERE.md for the release bundle or export instructions.
  pause
  exit /b 1
)
start "Mini-GPT" ".venv\Scripts\pythonw.exe" -m scripts.demo_gui
