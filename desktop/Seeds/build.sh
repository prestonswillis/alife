#!/bin/bash
# Build Seeds.app (the research viewer as a Mac app) into dist/, then copy it to ~/Applications.
#   desktop/Seeds/build.sh            build + install
#   desktop/Seeds/build.sh --no-install
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PY="$(command -v python3)"
APP="$ROOT/dist/Seeds.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
swiftc -O -o "$APP/Contents/MacOS/Seeds" "$HERE/main.swift" -framework Cocoa -framework WebKit
python3 "$HERE/make_icon.py" "$ROOT/dist" >/dev/null
cp "$ROOT/dist/Seeds.icns" "$APP/Contents/Resources/Seeds.icns"
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Seeds</string>
  <key>CFBundleDisplayName</key><string>Seeds</string>
  <key>CFBundleExecutable</key><string>Seeds</string>
  <key>CFBundleIdentifier</key><string>local.research.seeds</string>
  <key>CFBundleIconFile</key><string>Seeds</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>12.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
  <key>SeedsRoot</key><string>$ROOT</string>
  <key>SeedsPython</key><string>$PY</string>
</dict></plist>
PLIST
codesign --force --sign - "$APP" >/dev/null 2>&1 || true   # ad-hoc signature so macOS will open it
echo "built $APP"
if [ "${1:-}" != "--no-install" ]; then
  mkdir -p "$HOME/Applications"
  rm -rf "$HOME/Applications/Seeds.app"
  cp -R "$APP" "$HOME/Applications/Seeds.app"
  echo "installed $HOME/Applications/Seeds.app"
fi
