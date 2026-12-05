@echo off
setlocal
cd /d "%~dp0.."
set "PYTHON=.venv\Scripts\python.exe"
%PYTHON% --version >nul 2>nul
if errorlevel 1 set "PYTHON=python"

if /I "%~1"=="unit" goto unit
if /I "%~1"=="fake-server" goto fake_server
if /I "%~1"=="fake-client" goto fake_client
if /I "%~1"=="sessions" goto sessions
if /I "%~1"=="retry" goto retry

echo Usage:
echo   scripts\run_dsh_smoke.cmd unit
echo   scripts\run_dsh_smoke.cmd fake-server [normal^|missing-usage^|error^|transient^|hang]
echo   scripts\run_dsh_smoke.cmd fake-client
echo   scripts\run_dsh_smoke.cmd sessions .runtime\new-session-run
echo   scripts\run_dsh_smoke.cmd retry .runtime\new-retry-run
exit /b 2

:unit
%PYTHON% -m unittest discover -s tests -p "test_dsh_smoke.py" -v
exit /b %errorlevel%

:fake_server
set "MODE=%~2"
if "%MODE%"=="" set "MODE=normal"
%PYTHON% -m dsh_smoke.fake_deepseek_server --mode "%MODE%" --capture ".runtime\fake-model-requests.jsonl"
exit /b %errorlevel%

:fake_client
call :local_sdk
%PYTHON% -m dsh_smoke.role_smoke --base-url "http://127.0.0.1:8765/v1" --workspace ".runtime\workspace" --dsh-home ".runtime\dsh-home"
exit /b %errorlevel%

:sessions
if "%~2"=="" exit /b 2
call :local_sdk
%PYTHON% -m dsh_smoke.session_smoke --out "%~2"
exit /b %errorlevel%

:retry
if "%~2"=="" exit /b 2
call :local_sdk
%PYTHON% -m dsh_smoke.retry_smoke --out "%~2"
exit /b %errorlevel%

:local_sdk
if not defined MEDAGENT_DSH_SOURCE if exist "%CD%\.deps\dsh-pinned-files\python\sdk\src\deepseek_harness\api.py" set "MEDAGENT_DSH_SOURCE=%CD%\.deps\dsh-pinned-files"
if not defined MEDAGENT_DSH_SOURCE set "MEDAGENT_DSH_SOURCE=%CD%\.deps\deepseek-harness"
set "PYTHONPATH=%MEDAGENT_DSH_SOURCE%\python\sdk\src;%MEDAGENT_DSH_SOURCE%\python\sdk-runtime\src"
set "DSH_RUNTIME_MODE=node"
exit /b 0
