@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Build IndustrialDocQA

for %%I in ("%~dp0.") do set "PROJECT_ROOT=%%~fI"
set "PYTHONUTF8=1"
set "HF_HOME=%USERPROFILE%\.cache\huggingface"
set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "DEPS_STAMP=%~dp0.venv\.dependencies-ready"

if exist "%VENV_PY%" goto have_venv

echo [1/3] Creating Python virtual environment...
python -m venv ".venv"
if exist "%VENV_PY%" goto have_venv
py -3.11 -m venv ".venv"
if exist "%VENV_PY%" goto have_venv
py -3 -m venv ".venv"
if exist "%VENV_PY%" goto have_venv

echo ERROR: No usable Python installation was found.
where python
py -0p
pause
exit /b 1

:have_venv
if exist "%DEPS_STAMP%" goto check_backports

echo [2/3] Installing dependencies...
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 goto failed

echo Installing CPU PyTorch to keep the dist folder smaller...
"%VENV_PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 echo WARNING: CPU PyTorch download failed. Trying the default package source.

"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 goto failed
type nul > "%DEPS_STAMP%"

:check_backports
"%VENV_PY%" -c "import backports.tarfile" >nul 2>&1
if not errorlevel 1 goto build_app

echo Installing missing backports.tarfile dependency...
"%VENV_PY%" -m pip install "backports.tarfile==1.2.0"
if errorlevel 1 goto failed

:build_app
echo [3/3] Building with PyInstaller onedir mode...
"%VENV_PY%" "%~dp0build.py"
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo ERROR: Build failed. Check the error above.
pause
exit /b 1
