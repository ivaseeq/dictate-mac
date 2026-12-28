# Release an Apple Silicon build

1. Set the version in `src/dictate_mac/__init__.py` and commit the change.
   Tag the reviewed commit as `v<version>`. Push the tag to the fork.
2. The [macOS arm64 release build](.github/workflows/macos-release.yml) uses
   a fresh GitHub-hosted macOS runner with pinned Rust and `uv.lock` dependencies.
   It tests the source, adds third-party notices and the pinned certifi source,
   checks the bundle for local data, applies an ad-hoc signature, then verifies
   the binary from an extracted copy. It also builds the GPL-covered TinyASR
   helper offline from its corresponding-source archive.
3. Download the `dictate-mac-arm64` workflow artifact. On Apple Silicon run
   `shasum -a 256 -c DictateMac-v<version>-macos-arm64.zip.sha256` and check
   the extracted app with `codesign --verify --deep --strict`. Create a
   GitHub draft release for the tag. Upload the ZIP and the adjacent
   `.zip.sha256` file, and `TinyASR-v<version>-corresponding-source.tar.gz`
   with their original names. Include the release notes.
4. Publish the release and check the public download and checksum. Test
   the exact version with `mise install github:ivaseeq/dictate-mac@<version>`.
   Check the app under `mise where github:ivaseeq/dictate-mac@<version>`.
   `CFBundleName` and the archive folder are both
   `DictateMac Phrase Insertion`, and the bundle ID is
   `com.local.dictate-mac.phrase-insertion`.

Ad-hoc signing checks bundle integrity. macOS can require first-launch
approval and may request Accessibility, Input Monitoring or Microphone
permissions again after an update. The release contains no ASR model weights.
Supported models download separately. Component notices and corresponding
source information are inside `Contents/Resources/ThirdPartyNotices`.
