@echo off
rem Installs the TRELLIS.2 engine (Python packages + model weights) without starting its own app.
rem Uses the launcher scripts that ship with the TRELLIS.2 Windows release.
setlocal
set "TOOLS=%~dp0..\..\engines\trellis2\tools"
call "%TOOLS%\environment.bat"
if %ERRORLEVEL% neq 0 (
    echo [studio] environment.bat failed
    exit /b 1
)
call "%TOOLS%\ensure-installed.bat"
if %ERRORLEVEL% neq 0 (
    echo [studio] ensure-installed.bat failed
    exit /b 1
)
echo [studio] TRELLIS.2 installation OK
exit /b 0
