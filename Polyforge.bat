@echo off
rem Polyforge : lance le serveur local et ouvre l'interface dans le navigateur (http://127.0.0.1:7878).
rem Ferme cette fenetre pour arreter le studio.
setlocal
title Polyforge
set "ROOT=%~dp0"
set "PY=%ROOT%engines\trellis2\code\venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Le moteur 3D n'est pas installe. Lance d'abord Installer.bat
  pause
  exit /b 1
)
set PYTHONNOUSERSITE=1
set PYTHONPATH=
set PYTHONHOME=
set PYTHONIOENCODING=utf-8
set "HF_HOME=%ROOT%engines\trellis2\code\models"
set HF_HUB_OFFLINE=1
set HF_HUB_DISABLE_TELEMETRY=1
cd /d "%ROOT%studio"
"%PY%" -m studio.server --open %*
if errorlevel 1 pause
