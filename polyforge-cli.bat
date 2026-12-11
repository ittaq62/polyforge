@echo off
rem Polyforge en ligne de commande. Exemple : polyforge-cli generate "un coffre au tresor" --export unity --out C:\MonJeu\Assets
setlocal
set "ROOT=%~dp0"
set "PY=%ROOT%engines\trellis2\code\venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Le moteur 3D n'est pas installe. Lance d'abord Installer.bat
  exit /b 1
)
set PYTHONNOUSERSITE=1
set PYTHONPATH=
set PYTHONHOME=
set PYTHONIOENCODING=utf-8
"%PY%" "%ROOT%studio\cli.py" %*
