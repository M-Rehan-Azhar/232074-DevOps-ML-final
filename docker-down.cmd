@echo off
REM Stops and removes the containers and network (images and source files are kept).
cd /d "%~dp0"
docker compose down
docker compose ps
pause
