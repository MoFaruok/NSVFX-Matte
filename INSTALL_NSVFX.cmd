@echo off
echo NSVFX-Matte Portable Setup
echo Checking the bundled AI runtime and NVIDIA GPU. Please wait...
call "%~dp0SETUP_NSVFX.cmd" -Install %*
if not errorlevel 1 pause
