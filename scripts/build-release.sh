#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
test "$(uname -m)" = arm64
version=$(.venv/bin/python -c 'from dictate_mac import __version__; print(__version__)')
if [[ "${GITHUB_REF_TYPE:-}" == tag ]]; then
    test "$GITHUB_REF_NAME" = "v$version"
fi
./build.sh
app="dist/DictateMac Phrase Insertion.app"
macos_major=$(sw_vers -productVersion | cut -d. -f1)
/usr/libexec/PlistBuddy -c "Set LSMinimumSystemVersion $macos_major.0" "$app/Contents/Info.plist"
mkdir -p release
source_archive="release/TinyASR-v$version-corresponding-source.tar.gz"
.venv/bin/python scripts/bundle-notices.py "$app" uv.lock "$source_archive"
.venv/bin/python scripts/audit-bundle.py "$app"
codesign --force --sign - "$app"
codesign --verify --deep --strict "$app"
name="DictateMac-v$version-macos-arm64.zip"
ditto -c -k --sequesterRsrc --keepParent "$app" "release/$name"
(cd release && shasum -a 256 "$name" > "$name.sha256")
unzip -tq "release/$name"
verify_dir=$(mktemp -d)
trap 'rm -rf "$verify_dir"' EXIT
ditto -x -k "release/$name" "$verify_dir"
verified="$verify_dir/${app##*/}"
codesign --verify --deep --strict "$verified"
test "$("$verified/Contents/MacOS/DictateMac" --version)" = "dictate-mac $version"
test "$(lipo -archs "$verified/Contents/MacOS/DictateMac")" = arm64
test "$(lipo -archs "$verified/Contents/MacOS/tinyasr-runner")" = arm64
mkdir "$verify_dir/source"
tar -xzf "$source_archive" -C "$verify_dir/source"
(
    cd "$verify_dir/source/tinyasr-corresponding-source"
    ./scripts/build-tinyasr.sh
)
test "$(/usr/libexec/PlistBuddy -c 'Print CFBundleIdentifier' "$verified/Contents/Info.plist")" = com.local.dictate-mac.phrase-insertion
test "$(/usr/libexec/PlistBuddy -c 'Print CFBundleName' "$verified/Contents/Info.plist")" = "DictateMac Phrase Insertion"
resources="$verified/Contents/Resources"
PYTHONHOME="$resources" \
PYTHONPATH="$resources/lib/python3.13:$resources/lib/python313.zip:$resources/lib/python3.13/lib-dynload:$resources/lib" \
    "$verified/Contents/MacOS/python" -B scripts/check-start-tone.py "$verified"
