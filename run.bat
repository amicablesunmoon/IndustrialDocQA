@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title IndustrialDocQA Launcher

set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
if not defined HF_HOME set "HF_HOME=%USERPROFILE%\.cache\huggingface"
set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "DEPS_STAMP=%~dp0.venv\.dependencies-ready"

if exist "%VENV_PY%" goto have_venv

echo [1/3] Creating Python virtual environment...
python -m venv ".venv"
if exist "%VENV_PY%" goto have_venv

echo [1/3] Trying Python launcher 3.11...
py -3.11 -m venv ".venv"
if exist "%VENV_PY%" goto have_venv

echo [1/3] Trying the default Python launcher...
py -3 -m venv ".venv"
if exist "%VENV_PY%" goto have_venv

echo.
echo ERROR: No usable Python installation was found.
echo Open PowerShell and run: python --version
echo If that command works, copy its full output and report it.
where python
py -0p
pause
exit /b 1

:have_venv
if exist "%DEPS_STAMP%" goto launch

echo [2/3] Installing dependencies. The first run can take several minutes...
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 goto pip_failed

echo Installing CPU PyTorch to keep the packaged app smaller...
"%VENV_PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 echo WARNING: CPU PyTorch download failed. Trying the default package source.

"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 goto pip_failed
type nul > "%DEPS_STAMP%"

:launch
set "QT_RUNTIME_DIR=%~dp0.venv\Lib\site-packages\PyQt5\Qt5\bin"
if not exist "%QT_RUNTIME_DIR%" goto launch_app
echo Updating PyQt5 VC runtime DLLs from Windows...
for %%F in (msvcp140.dll msvcp140_1.dll msvcp140_2.dll vcruntime140.dll vcruntime140_1.dll concrt140.dll) do if exist "%SystemRoot%\System32\%%F" copy /Y "%SystemRoot%\System32\%%F" "%QT_RUNTIME_DIR%\%%F" >nul

:launch_app
if not exist ".env" if exist ".env.example" copy /Y ".env.example" ".env" >nul

echo [3/3] Starting IndustrialDocQA...
echo The Chinese embedding model is downloaded on first import or question.
echo Keep this console open while the application is running.
"%VENV_PY%" "%~dp0main.py"
if not errorlevel 1 exit /b 0

echo.
echo ERROR: The application exited with an error. Copy the text above.
pause
exit /b 1

:pip_failed
echo.
echo ERROR: Dependency installation failed.
echo Check the first error above and the network connection.
pause
exit /b 1
