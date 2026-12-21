@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || py -3.11 -m venv .venv || python -m venv .venv || goto fail
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import sys; assert (3,10)<=sys.version_info[:2]<=(3,12), 'Install Python 3.12 and recreate .venv'" || goto fail
if not exist ".venv\ready" (
  "%PY%" -m pip install -r requirements.txt || goto fail
  echo OK > ".venv\ready"
)
"%PY%" -c "from pathlib import Path; from secrets import token_hex; p=Path('.env'); p.exists() or p.write_text(Path('.env.example').read_text().replace('replace-with-a-long-random-secret-key',token_hex(32)))" || goto fail
"%PY%" scripts\init_database.py --setup || goto fail
echo Open http://127.0.0.1:5000/login
"%PY%" app.py
pause
exit /b
:fail
echo Check Python 3.12, internet, XAMPP MySQL and .env. See START_HERE.txt.
pause
exit /b 1
