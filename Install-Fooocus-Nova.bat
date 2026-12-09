@echo off
title Fooocus Nova - Setup
setlocal
cd /d "%~dp0"
rem Let Windows PowerShell 5.1 initialize its own module search path.
set "PSModulePath="
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0installer\Setup.ps1" %*
if errorlevel 1 (
    pause
    exit /b 1
)
