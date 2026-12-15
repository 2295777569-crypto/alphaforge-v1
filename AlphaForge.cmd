@echo off
setlocal
chcp 65001 >nul
set "PYTHONUTF8=1"
pushd "%~dp0" || exit /b 1
set "PY=.venv-market\Scripts\python.exe"
if exist "%PY%" goto dependencies
py -3.12 -V >nul 2>&1
if errorlevel 1 goto fallback
py -3.12 -m venv .venv-market || goto failed
goto dependencies

:fallback
python -c "import sys; sys.exit(not ((3,11) <= sys.version_info[:2] <= (3,13)))" >nul 2>&1
if errorlevel 1 goto missing
python -m venv .venv-market || goto failed

:dependencies
"%PY%" -c "import akshare, baostock, pandas, scipy, yaml, requests; from importlib.metadata import version; assert version('akshare')=='1.20.78' and version('baostock')=='0.9.4' and pandas.__version__.startswith('2.')" >nul 2>&1
if not errorlevel 1 goto run
echo Installing AlphaForge dependencies...
"%PY%" -m pip install --disable-pip-version-check -r requirements-market.txt || goto failed

:run
"%PY%" -u market.py %*
if errorlevel 1 goto failed
popd
exit /b 0

:missing
echo Please install Python 3.12 64-bit from https://www.python.org/downloads/windows/
echo Select "Add Python to PATH", then open AlphaForge.cmd again.
:failed
if "%~1"=="" pause
popd
exit /b 1
