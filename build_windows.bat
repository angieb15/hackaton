@echo off
rem Builds "Second Look" for Windows (run on a Windows PC, from this folder):
rem     build_windows.bat
rem Needs Python 3.12 from python.org (tick "Add python.exe to PATH" when installing).
rem Result: dist\Second Look\Second Look.exe  (keep the whole "Second Look" folder together)
setlocal
cd /d "%~dp0"

if not exist venv python -m venv venv || goto :error
call venv\Scripts\activate.bat || goto :error
python -m pip install -q --upgrade pip
pip install -q -r requirements-desktop.txt || goto :error

rem app icon: assets\icon.png -> assets\icon.ico
python -c "from PIL import Image; Image.open('assets/icon.png').save('assets/icon.ico', sizes=[(16,16),(24,24),(32,32),(48,48),(64,64),(128,128),(256,256)])" || goto :error

rem (the excluded packages are not used by the station)
pyinstaller --noconfirm --clean --windowed ^
  --name "Second Look" ^
  --icon assets\icon.ico ^
  --add-data "static;static" ^
  --add-data "models;models" ^
  --exclude-module sklearn --exclude-module joblib --exclude-module pandas ^
  --exclude-module tkinter --exclude-module pytest --exclude-module tensorboard ^
  desktop.py || goto :error

echo.
echo Done: dist\Second Look\Second Look.exe
echo Scans and records will be kept in: %USERPROFILE%\Documents\Second Look\
exit /b 0

:error
echo.
echo Build failed - see the messages above.
exit /b 1
