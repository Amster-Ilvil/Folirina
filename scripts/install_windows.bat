@echo off
chcp 65001 >nul
rem Folirina Windows source install (counterpart of scripts/install_macos.command)
setlocal EnableExtensions
cd /d "%~dp0\.."

set "PY="
where py >nul 2>nul
if not errorlevel 1 (
    for %%V in (3.13 3.12 3.11) do (
        if not defined PY (
            py -%%V -c "import sys; raise SystemExit(0 if sys.version_info >= (3,11) else 1)" >nul 2>nul
            if not errorlevel 1 set "PY=py -%%V"
        )
    )
)
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo [Folirina] Python 3.11+ was not found. Install Python 3.11-3.13 and enable Add to PATH.
    exit /b 1
)
%PY% -c "import sys; raise SystemExit(0 if sys.version_info >= (3,11) else 1)" >nul 2>nul
if errorlevel 1 (
    echo [Folirina] Python 3.11 or newer is required.
    exit /b 1
)
if not exist "%SystemRoot%\System32\vcruntime140.dll" (
    echo [Folirina] Microsoft Visual C++ Redistributable x64 is missing.
    echo [Folirina] Torch / Koharu cannot load without it. Install:
    echo [Folirina] https://aka.ms/vs/17/release/vc_redist.x64.exe
)

if not exist ".venv\Scripts\python.exe" (
    echo [Folirina] Creating local .venv ...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo [Folirina] Failed to create .venv.
        exit /b 1
    )
)

echo [Folirina] Installing GUI dependencies ...
".venv\Scripts\python.exe" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 exit /b 1
".venv\Scripts\python.exe" -m pip install -e ".[gui,roundtrip]"
if errorlevel 1 (
    echo [Folirina] Dependency install failed. Check the network or proxy and retry.
    exit /b 1
)
echo [Folirina] Checking NVIDIA CUDA driver ...
".venv\Scripts\python.exe" -c "from manga_hd_transfer.cuda_runtime import cuda_torch_plan, probe_nvidia; gpu=probe_nvidia(); plan=cuda_torch_plan(gpu); print('[Folirina] ' + (gpu.detail if gpu.present else 'No NVIDIA driver; models will use CPU until a CUDA GPU is available.')); print('[Folirina] CUDA Torch plan: ' + (plan.tag + ' torch ' + plan.torch_version if plan else 'CPU'))"
if errorlevel 1 (
    echo [Folirina] GPU probe failed; the app can still start and will use CPU.
)
echo [Folirina] Checking Windows GPU plan. Model runtimes install only when that model is used.
".venv\Scripts\python.exe" -c "from manga_hd_transfer.windows_gpu_runtime import hardware_adapters, list_dxgi_adapters, onnx_runtime_plan; adapters=list_dxgi_adapters(); print('[Folirina] DXGI adapters: ' + ('; '.join(a.name + (' [software]' if a.software else '') for a in adapters) or 'none')); print('[Folirina] Hardware GPUs: ' + (', '.join(a.name for a in hardware_adapters()) or 'none')); print('[Folirina] ONNX plan: ' + onnx_runtime_plan().detail); print('[Folirina] GPU ONNX Runtime is installed the first time an ONNX model runs.')"
if errorlevel 1 (
    echo [Folirina] GPU probe failed; the app can still start and will use CPU.
)
echo [Folirina] Install complete. Run scripts\launch_windows.bat
echo [Folirina] Models and the isolated Torch runtime install when that model is first used. NVIDIA machines get the CUDA wheel at that time.
exit /b 0
