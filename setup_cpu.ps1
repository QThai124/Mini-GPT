param([string]$PythonExecutable)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$venvPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$probe = "import sys, sysconfig, tkinter; from pathlib import Path; assert sys.platform == 'win32' and Path(sysconfig.get_path('scripts')).name.lower() == 'scripts' and (3,12) <= sys.version_info[:2] < (3,14); print(sys.executable)"
if (-not (Test-Path -LiteralPath $venvPython)) {
    if (Test-Path -LiteralPath (Join-Path $PSScriptRoot '.venv')) {
        throw "The existing .venv is not a Windows environment. Preserve or rename it, then rerun setup."
    }
    $candidates = @()
    if ($PythonExecutable) {
        $candidates += @{ Command = $PythonExecutable; Arguments = @() }
    } else {
        $launcher = Get-Command py -ErrorAction SilentlyContinue
        if ($launcher) {
            $candidates += @{ Command = $launcher.Source; Arguments = @('-3.13') }
            $candidates += @{ Command = $launcher.Source; Arguments = @('-3.12') }
        }
        $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
        if ($pythonCommand) { $candidates += @{ Command = $pythonCommand.Source; Arguments = @() } }
    }
    $selectedPython = $null
    foreach ($candidate in $candidates) {
        try {
            $candidateArgs = $candidate.Arguments
            $result = @(& $candidate.Command @candidateArgs -c $probe 2>$null)
            if ($LASTEXITCODE -eq 0 -and $result -and (Test-Path -LiteralPath ([string]$result[-1]))) {
                $selectedPython = [string]$result[-1]
                break
            }
        } catch { continue }
    }
    if (-not $selectedPython) { throw "Install Windows Python 3.12 or 3.13 with Tcl/Tk, or pass -PythonExecutable C:\path\to\python.exe. Unix/MSYS Python is unsupported by this Windows launcher." }
    & $selectedPython -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Could not create the project environment" }
}
& $venvPython -c $probe
if ($LASTEXITCODE -ne 0) { throw "The project environment requires Windows Python 3.12 or 3.13 with Tcl/Tk" }
& $venvPython -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) { throw "PyTorch installation failed" }
& $venvPython -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
& $venvPython -m scripts.doctor --require-gui
if ($LASTEXITCODE -ne 0) { throw "Environment check failed; read the diagnostic above" }
Write-Host "Ready. Open RUN_COURSE_DEMO.cmd for topic 9, or RUN_DEMO.cmd for the general demo."
