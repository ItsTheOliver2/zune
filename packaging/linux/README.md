# Linux AppImage packaging

The Linux AppImage is built from the Zune desktop application and the packaging
sources in this directory.

## Build locally

From the repository root:

```bash
cargo build --release --manifest-path gui/zune-desktop/Cargo.toml
```

Install the x86_64 [linuxdeploy AppImage](https://github.com/linuxdeploy/linuxdeploy)
and make it executable, then run:

```bash
LINUXDEPLOY="$PWD/linuxdeploy.AppImage" bash packaging/linux/build-appimage.sh
```

The script creates `Zune-x86_64.AppImage` in the current directory. It also
accepts `ZUNE_BINARY`, `APP_DIR`, and `OUTPUT_DIR` environment variables for
custom build locations.

## Source files

- `build-appimage.sh` assembles the AppDir and invokes linuxdeploy.
- `zune.desktop` defines the Linux desktop launcher entry.
- `zune.svg` is the application icon.

The GitHub Actions workflow calls this same script, so local and CI packaging
use the same checked-in source rather than generating launcher metadata inline.
