@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" scripts\init_database.py --reset-admin
pause
