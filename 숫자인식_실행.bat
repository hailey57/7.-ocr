@echo off
setlocal
cd /d "%~dp0"

set "PYW=%LOCALAPPDATA%\Programs\Python\Python313\pythonw.exe"
set "PY=%LOCALAPPDATA%\Programs\Python\Python313\python.exe"

if exist "%PYW%" goto found
set "PYW=pythonw"
set "PY=python"

:found
if not exist "model.joblib" goto train
goto launch

:train
echo Training model, please wait...
"%PY%" train_model.py
if errorlevel 1 goto trainfail
goto launch

:trainfail
echo.
echo Training failed. See the error messages above.
pause
exit /b 1

:launch
start "" "%PYW%" "%~dp0app.pyw"
exit /b 0
