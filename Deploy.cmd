@echo off
setlocal
pushd "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0deploy.ps1" %*
set "DEPLOY_EXIT=%ERRORLEVEL%"
popd
if not "%DEPLOY_EXIT%"=="0" pause
exit /b %DEPLOY_EXIT%
