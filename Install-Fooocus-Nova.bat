@echo off
title Fooocus Nova - Setup
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0installer\Setup.ps1" %*
if errorlevel 1 (
    pause
    exit /b 1
)
