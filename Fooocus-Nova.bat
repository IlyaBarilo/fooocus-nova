@echo off
title Fooocus Nova
setlocal
cd /d "%~dp0"
if not exist "local\.cache\windows\python_embeded\python.exe" (
    call Install-Fooocus-Nova.bat -AppOnly
    if errorlevel 1 exit /b 1
)
"local\.cache\windows\python_embeded\python.exe" -s -u devtools\reference\reference.py run --open-browser %*
if errorlevel 1 (
    pause
    exit /b 1
)
