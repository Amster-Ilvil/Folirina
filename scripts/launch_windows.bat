@echo off
chcp 65001 >nul
rem Folirina Windows launcher (counterpart of scripts/launch_macos.command)
setlocal EnableExtensions
cd /d "%~dp0\.."

if not exist ".venv\Scripts\python.exe" (
    echo [Folirina] Local environment missing; running install first ...
    call "%~dp0install_windows.bat"
    if errorlevel 1 exit /b 1
)

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if defined FOLIRINA_MODEL_HOME if not defined TORCH_HOME set "TORCH_HOME=%FOLIRINA_MODEL_HOME%\torch"

rem Install the GPU ONNX wheel before the GUI imports onnxruntime.
".venv\Scripts\python.exe" -c "from manga_hd_transfer.windows_gpu_runtime import ensure_windows_onnx_runtime; print('[Folirina] ' + ensure_windows_onnx_runtime())"
if errorlevel 1 (
    echo [Folirina] ONNX GPU setup failed; continuing with the current runtime.
)

".venv\Scripts\python.exe" "%~dp0..\run_gui.py"
exit /b %ERRORLEVEL%
