@echo off
setlocal
set OMP_NUM_THREADS=2
set HF_HUB_OFFLINE=1
cd /d "%~dp0backend" || goto fail
if not exist "venv\Scripts\python.exe" (
  python -m venv venv || goto fail
)
venv\Scripts\python.exe -B startup_check.py
if errorlevel 3 goto fail
if errorlevel 2 goto running
if errorlevel 1 goto fail
venv\Scripts\python.exe -c "from importlib.util import find_spec; import sys; sys.exit(any(find_spec(m) is None for m in 'fastapi uvicorn python_multipart torch torchvision transformers timm PIL numpy cv2'.split()))"
if errorlevel 1 (
  venv\Scripts\python.exe -m pip install -r tested-versions.txt || goto fail
)
echo Open http://127.0.0.1:8000/app/ once startup completes.
venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
if errorlevel 1 goto fail
exit /b 0
:running
echo Use the existing server or stop it before starting another copy.
pause
exit /b 0
:fail
echo Check Python and dependencies. See README.md for manual setup.
pause
exit /b 1
