@echo off
cd /d "%~dp0"
python -m uvicorn web_app:app --reload
