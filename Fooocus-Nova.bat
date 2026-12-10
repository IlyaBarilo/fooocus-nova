@echo off
title Fooocus Nova
setlocal
cd /d "%~dp0"
if not exist ".git" if exist "app\classic\build_info.json" if not exist "data\.installation-layout-v2" (
    set "PSModulePath="
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0installer\Migrate-InstallationData.ps1"
    if errorlevel 1 exit /b 1
)
if not exist "data\.cache\windows\python_embeded\python.exe" (
    call Install-Fooocus-Nova.bat -AppOnly
    if errorlevel 1 exit /b 1
)
"data\.cache\windows\python_embeded\python.exe" -s -u devtools\reference\reference.py run --open-browser %*
if errorlevel 1 (
    pause
    exit /b 1
)
