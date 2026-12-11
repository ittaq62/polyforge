@echo off
rem Polyforge - installation : moteurs (TRELLIS.2, Blender), modeles d'IA, complements. Peut etre relance sans risque.
setlocal
set "ROOT=%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%studio\scripts\install_engines.ps1"
if errorlevel 1 (
  echo Echec de l'installation des moteurs
  pause
  exit /b 1
)
call "%ROOT%studio\scripts\install_trellis.bat"
if errorlevel 1 (
  echo Echec de l'installation du moteur TRELLIS.2
  pause
  exit /b 1
)
set PYTHONNOUSERSITE=1
set PYTHONPATH=
set PYTHONHOME=
set "HF_HOME=%ROOT%engines\trellis2\code\models"
set HF_HUB_OFFLINE=
"%ROOT%engines\trellis2\code\venv\Scripts\python.exe" "%ROOT%studio\scripts\setup_extras.py"
if errorlevel 1 (
  echo Echec de l'installation des complements
  pause
  exit /b 1
)
echo.
echo Installation terminee. Lance Polyforge.bat
pause
