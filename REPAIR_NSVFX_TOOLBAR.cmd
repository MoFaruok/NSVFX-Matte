@echo off
setlocal
echo NSVFX - Repair toolbar link only
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0repair_nsvfx_toolbar.ps1"
set "NSVFX_EXIT=%ERRORLEVEL%"
pause
exit /b %NSVFX_EXIT%
