@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Run setup_cpu.ps1 first. See START_HERE.md.
  pause
  exit /b 1
)
start "Mini-GPT" ".venv\Scripts\pythonw.exe" -m scripts.demo_gui --course
