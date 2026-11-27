#!/bin/zsh
# Build the two macOS desktop apps (default: on the Desktop):
#   "Speech Emotion Recognition.app"  the full web app (Live, Upload, Dataset, Performance) in the browser
#   "Speech Emotion Widget.app"       only the compact live widget, in a small window
#   zsh scripts/install_desktop_app.sh            # -> ~/Desktop/
#   zsh scripts/install_desktop_app.sh /some/dir  # -> /some/dir/
set -e
PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="${1:-$HOME/Desktop}"
PYTHON="$(command -v python3)"
[ -x /opt/anaconda3/bin/python3 ] && PYTHON=/opt/anaconda3/bin/python3
"$PYTHON" -c "import streamlit, torch, transformers, websockets" || { echo "python3 at $PYTHON lacks the requirements"; exit 1; }

TMP="$(mktemp -d)"
"$PYTHON" "$PROJECT/scripts/make_app_icon.py" "$TMP/icon.iconset"
iconutil -c icns "$TMP/icon.iconset" -o "$TMP/applet.icns"

build() {   # build NAME WIDGET_MODE BUNDLE_ID
  local DEST="$DIR/$1.app"
  sed -e "s|__PROJECT_DIR__|$PROJECT|" -e "s|__PYTHON__|$PYTHON|" -e "s|__WIDGET__|$2|" \
      "$PROJECT/app/desktop_launcher.applescript" > "$TMP/launcher.applescript"
  rm -rf "$DEST"
  osacompile -s -o "$DEST" "$TMP/launcher.applescript"
  cp "$TMP/applet.icns" "$DEST/Contents/Resources/applet.icns"
  # osacompile also sets CFBundleIconName, which makes macOS show the default script icon from Assets.car
  /usr/libexec/PlistBuddy -c "Delete :CFBundleIconName" "$DEST/Contents/Info.plist" 2>/dev/null || true
  /usr/libexec/PlistBuddy -c "Set :CFBundleName $1" "$DEST/Contents/Info.plist" 2>/dev/null || true
  /usr/libexec/PlistBuddy -c "Add :CFBundleIdentifier string $3" "$DEST/Contents/Info.plist" 2>/dev/null || true
  touch "$DEST"
  codesign --force --deep -s - "$DEST" 2>/dev/null   # re-sign (ad hoc) after editing the bundle
  echo "Installed: $DEST"
}
build "Speech Emotion Recognition" 0 local.speech-emotion-recognition
build "Speech Emotion Widget" 1 local.speech-emotion-widget
rm -rf "$TMP"
echo "(project: $PROJECT, python: $PYTHON)"
