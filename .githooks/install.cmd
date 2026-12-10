@echo off
setlocal
cd /d "%~dp0.."
if errorlevel 1 exit /b 1

for /f "delims=" %%P in ('git rev-parse --path-format^=absolute --git-path info/exclude') do set "NOVA_EXCLUDE=%%P"
if not defined NOVA_EXCLUDE exit /b 1
set "NOVA_EXCLUDE=%NOVA_EXCLUDE:/=\%"
for %%P in ("%NOVA_EXCLUDE%") do if not exist "%%~dpP" mkdir "%%~dpP"
findstr /x /l /c:"# Fooocus Nova managed exclusions v3" "%NOVA_EXCLUDE%" > nul 2> nul
if errorlevel 1 (
    >>"%NOVA_EXCLUDE%" echo(
    type ".githooks\exclude" >> "%NOVA_EXCLUDE%" || exit /b 1
    >>"%NOVA_EXCLUDE%" echo # Fooocus Nova managed exclusions v3
)

git config --local core.hooksPath .githooks
exit /b %errorlevel%
