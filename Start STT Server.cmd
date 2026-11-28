@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0service.ps1" start
timeout /t 3 >nul
