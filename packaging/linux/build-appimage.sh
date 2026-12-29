#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
APP_DIR="${APP_DIR:-"$ROOT_DIR/AppDir"}"
BINARY="${ZUNE_BINARY:-"$ROOT_DIR/gui/zune-desktop/target/release/zune-desktop"}"
DESKTOP_FILE="$ROOT_DIR/packaging/linux/zune.desktop"
ICON_FILE="$ROOT_DIR/packaging/linux/zune.svg"
OUTPUT_DIR="${OUTPUT_DIR:-"$PWD"}"

if [[ ! -x "$BINARY" ]]; then
  echo "Zune desktop binary not found or not executable: $BINARY" >&2
  echo "Build it first with: cargo build --release --manifest-path gui/zune-desktop/Cargo.toml" >&2
  exit 1
fi

for source_file in "$DESKTOP_FILE" "$ICON_FILE"; do
  if [[ ! -f "$source_file" ]]; then
    echo "Required packaging source is missing: $source_file" >&2
    exit 1
  fi
done

LINUXDEPLOY="${LINUXDEPLOY:-linuxdeploy}"
if [[ ! "$LINUXDEPLOY" = */* ]]; then
  LINUXDEPLOY="$(command -v "$LINUXDEPLOY" || true)"
fi
if [[ -z "$LINUXDEPLOY" || ! -x "$LINUXDEPLOY" ]]; then
  echo "linuxdeploy not found. Install it or set LINUXDEPLOY to its path." >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
cd "$OUTPUT_DIR"

"$LINUXDEPLOY" \
  --appdir "$APP_DIR" \
  --executable "$BINARY" \
  --desktop-file "$DESKTOP_FILE" \
  --icon-file "$ICON_FILE" \
  --output appimage

APPIMAGE="$OUTPUT_DIR/Zune-x86_64.AppImage"
if [[ ! -f "$APPIMAGE" ]]; then
  echo "linuxdeploy finished but did not create $APPIMAGE" >&2
  exit 1
fi

chmod +x "$APPIMAGE"
file "$APPIMAGE"
echo "Created: $APPIMAGE"
