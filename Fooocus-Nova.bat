@echo off
title Fooocus Nova
echo Fooocus Nova ...
setlocal
cd /d "%~dp0"
rem Let Windows PowerShell 5.1 initialize its own module search path.
set "PSModulePath="
if /i "%~1"=="setup" goto setup

if not exist ".git" if exist "app\classic\build_info.json" if not exist "data\.installation-layout-v2" (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0installer\Migrate-InstallationData.ps1"
    if errorlevel 1 goto failed
)

set "runtime=data\.cache\windows\python_embeded"
if exist "%runtime%\python.exe" if exist "%runtime%\.runtime-ready" goto launch
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0installer\Setup.ps1"
if errorlevel 1 goto failed

:launch
(
    rem Parse the exit handling before an update can replace this BAT file.
    "%runtime%\python.exe" -s -u -X utf8 installer\windows_launcher.py %*
    if errorlevel 1 (
        pause
        exit /b 1
    )
    exit /b 0
)

:setup
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0installer\Setup.ps1" %*
if errorlevel 1 goto failed
exit /b 0

:failed
pause
exit /b 1
