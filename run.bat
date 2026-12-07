@echo off
REM One-command launcher for Windows.
REM   run.bat setup                      create .venv and install requirements
REM   run.bat predict <image> [out.png]  segment one image
REM   run.bat video <input.mp4> [out.mp4] segment every frame of a video
REM   run.bat train                      train a new model (needs the dataset in data\yamaha_v0)
setlocal
cd /d "%~dp0"

if not exist .venv (
  echo ^>^> Creating virtual environment in .venv
  python -m venv .venv || goto :error
)
call .venv\Scripts\activate.bat
if not exist .venv\.installed (
  echo ^>^> Installing requirements ^(first run only^)
  python -m pip install --upgrade pip
  pip install -r requirements.txt || goto :error
  type nul > .venv\.installed
)

if /i "%~1"=="setup"   ( echo ^>^> Ready. & goto :eof )
if /i "%~1"=="predict" goto :predict
if /i "%~1"=="video"   goto :video
if /i "%~1"=="train"   ( python train.py --config config\config.yaml & goto :eof )
echo Usage: run.bat [setup ^| predict ^<image^> [out.png] ^| video ^<input.mp4^> [out.mp4] ^| train]
goto :eof

:predict
if "%~2"=="" ( echo Usage: run.bat predict ^<image^> [out.png] & goto :eof )
if "%~3"=="" ( python test.py --image "%~2" ) else ( python test.py --image "%~2" --save "%~3" )
goto :eof

:video
if "%~2"=="" ( echo Usage: run.bat video ^<input.mp4^> [out.mp4] & goto :eof )
set OUT=%~3
if "%OUT%"=="" set OUT=media\output_segmented.mp4
python process_video.py --input "%~2" --output "%OUT%"
goto :eof

:error
echo Something went wrong. See the messages above.
exit /b 1
