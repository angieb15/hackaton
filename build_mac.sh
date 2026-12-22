#!/bin/bash
# Builds "Second Look.app" (run on a Mac, from this folder):
#     bash build_mac.sh
# Result: dist/Second Look.app  -> drag it into Applications.
set -e
cd "$(dirname "$0")"

if [ ! -d venv ]; then python3 -m venv venv; fi
source venv/bin/activate
pip install -q -r requirements-desktop.txt

# app icon: assets/icon.png -> assets/icon.icns
ICONSET=assets/icon.iconset
rm -rf "$ICONSET" && mkdir -p "$ICONSET"
for s in 16 32 128 256 512; do
  sips -z $s $s assets/icon.png --out "$ICONSET/icon_${s}x${s}.png" >/dev/null
  sips -z $((s*2)) $((s*2)) assets/icon.png --out "$ICONSET/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o assets/icon.icns
rm -rf "$ICONSET"

# (the excluded packages are not used by the station; an older venv may still hold them)
pyinstaller --noconfirm --clean --windowed \
  --name "Second Look" \
  --icon assets/icon.icns \
  --osx-bundle-identifier org.secondlook.station \
  --add-data "static:static" \
  --add-data "models:models" \
  --exclude-module sklearn --exclude-module joblib --exclude-module pandas \
  --exclude-module tkinter --exclude-module pytest --exclude-module tensorboard \
  desktop.py

# the camera: macOS shows this sentence when it asks for permission; then the bundle is sealed again
APP="dist/Second Look.app"
plutil -replace NSCameraUsageDescription -string "Second Look uses the camera to photograph the gel sheets." "$APP/Contents/Info.plist"
codesign --force --sign - "$APP"

echo ""
echo "Done: dist/Second Look.app"
echo "Scans and records will be kept in: ~/Documents/Second Look/"
