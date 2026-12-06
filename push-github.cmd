@echo off
REM Pushes this repository to github.com/M-Rehan-Azhar/232074-DevOps-ML-final
REM Do not click inside this window while it runs (that pauses it).
cd /d "%~dp0"
set G=git -c safe.directory=* -c http.version=HTTP/1.1 -c http.postBuffer=524288000 -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=120
%G% remote get-url origin >nul 2>&1 || %G% remote add origin https://github.com/M-Rehan-Azhar/232074-DevOps-ML-final.git
%G% remote -v
%G% push -u origin main
if errorlevel 1 (
  echo Push failed - retrying once...
  %G% push -u origin main
)
%G% ls-remote --heads origin
%G% --no-pager log -1 --oneline
pause
