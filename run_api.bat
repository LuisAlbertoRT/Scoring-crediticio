@echo off
cd /d "%~dp0"
set PYTHONPATH=src
python -m uvicorn scoring_crediticio.api:app --reload --port 8000
pause
