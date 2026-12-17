@echo off
setlocal
echo NSVFX-Matte Network Setup
echo Only a small Nuke link is installed locally. Models and runtime stay on the server.
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_nsvfx_network.ps1" %*
set "NSVFX_EXIT=%ERRORLEVEL%"
pause
exit /b %NSVFX_EXIT%
