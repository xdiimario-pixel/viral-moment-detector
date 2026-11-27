@echo off
rem Launch the dashboard from the repository root, using the local venv.
cd /d "%~dp0.."
call venv\Scripts\activate
streamlit run app\streamlit_app.py
pause
