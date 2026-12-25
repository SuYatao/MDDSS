@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_innovation1_formal_ablation_comparison.ps1" %*
exit /b %ERRORLEVEL%
