#!/usr/bin/env bash
# setup.sh - install the Hexagon SDK and the aarch64 Hexagon tools inside this
# project, so that `make` works on a fresh clone.
#
#     ./setup.sh            (or: make setup)
#
# What it does, each step skipped if already done (safe to re-run):
#   1. downloads the community Hexagon SDK and the ARM64 ("open access")
#      Hexagon tools into .downloads/ (resumable), and checks their SHA-256;
#   2. unpacks the SDK to Hexagon_SDK/<version>/;
#   3. on an aarch64 host, unpacks the ARM64 tools over the SDK's
#      tools/HEXAGON_Tools. The SDK ships x86-64 tools only. If the SDK expects
#      a different tools version than the ARM64 download (6.7.0.0 expects
#      21.0.04; the ARM64 tools are 19.0.02), the x86-64 directory of that name
#      is replaced by a symbolic link to the ARM64 tools;
#   4. links run_main_on_hexagon, its DSP skeleton and the SDK docs here;
#   5. checks that the compiler runs.
#
# Needs: curl, unzip, tar, sha256sum, file, and about 12 GB of free disk space.
# Downloads and unpacked SDK are ignored by git (.gitignore).
#
# The SDK and tools are Qualcomm software under Qualcomm's license terms; this
# script only fetches them from Qualcomm's public download site.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DL="$ROOT/.downloads"

SDK_VERSION=6.7.0.0
SDK_URL=https://softwarecenter.qualcomm.com/api/download/software/sdks/Hexagon_SDK/Linux/Debian/6.7.0.0/Hexagon_SDK_Linux_6.7.0.zip
SDK_SHA256=3289f658c77f5048e4068dccb18375c6f6471ec616f21e1208d64f1eaca1d0eb

TOOLS_VERSION=19.0.02
TOOLS_URL=https://softwarecenter.qualcomm.com/api/download/software/tools/Hexagon_open_access/Linux/ARM64/Debian/19.0.02/Hexagon_open_access.Core.19.0.02.Linux-ARM64.tar.gz
TOOLS_SHA256=82f49d8e7e79402eb6fd71f2021e8714f15fc6564234de973daf0e4a962ce9ed

SDK="$ROOT/Hexagon_SDK/$SDK_VERSION"
HT="$SDK/tools/HEXAGON_Tools"

say()  { printf '\n== %s\n' "$*"; }
die()  { printf 'setup.sh: %s\n' "$*" >&2; exit 1; }

for t in curl unzip tar sha256sum file; do
    command -v "$t" >/dev/null || die "'$t' is required (sudo apt-get install $t)"
done

# fetch URL FILE SHA256: download (resuming a partial file) and verify.
fetch() {
    local url=$1 out="$DL/$2" sum=$3
    mkdir -p "$DL"
    if [ -f "$out" ] && echo "$sum  $out" | sha256sum -c --status; then
        echo "$2: already downloaded"
        return
    fi
    echo "$2: downloading"
    curl -fL --retry 3 -C - -o "$out" "$url" ||
        curl -fL --retry 3 -o "$out" "$url"        # server refused to resume: start over
    echo "$sum  $out" | sha256sum -c --status ||
        die "$2: SHA-256 mismatch. Delete $out and re-run; if it persists, Qualcomm changed the file (update the checksum in setup.sh after checking it)."
}

say "1. downloads"
fetch "$SDK_URL"   "$(basename "$SDK_URL")"   "$SDK_SHA256"
fetch "$TOOLS_URL" "$(basename "$TOOLS_URL")" "$TOOLS_SHA256"

say "2. Hexagon SDK $SDK_VERSION -> Hexagon_SDK/$SDK_VERSION"
if [ -f "$SDK/hexagon_sdk.json" ]; then
    echo "already unpacked"
else
    stage="$DL/unpack-sdk"
    rm -rf "$stage" && mkdir -p "$stage"
    unzip -q "$DL/$(basename "$SDK_URL")" -d "$stage"
    [ -f "$stage/Hexagon_SDK/$SDK_VERSION/hexagon_sdk.json" ] ||
        die "unexpected zip layout: no Hexagon_SDK/$SDK_VERSION/hexagon_sdk.json"
    mkdir -p "$ROOT/Hexagon_SDK"
    mv "$stage/Hexagon_SDK/$SDK_VERSION" "$SDK"
    rm -rf "$stage"
fi

# The tools version the SDK expects, from its manifest.
want=$(sed -n 's|.*"path": *"tools/HEXAGON_Tools/\([^"/]*\)".*|\1|p' "$SDK/hexagon_sdk.json" | head -1)
[ -n "$want" ] || die "can't find the HEXAGON_Tools version in $SDK/hexagon_sdk.json"

say "3. Hexagon tools (SDK expects $want; ARM64 download is $TOOLS_VERSION)"
if [ "$(uname -m)" != aarch64 ]; then
    echo "host is $(uname -m), not aarch64: keeping the SDK's own x86-64 tools"
elif file -L "$HT/$want/Tools/bin/"clang-[0-9]* 2>/dev/null | grep -q aarch64; then
    echo "already the ARM64 tools"
else
    mkdir -p "$HT/$TOOLS_VERSION"
    # The tarball has no top-level directory (Documents/, Tools/, ...).
    tar xzf "$DL/$(basename "$TOOLS_URL")" -C "$HT/$TOOLS_VERSION"
    if [ "$want" != "$TOOLS_VERSION" ]; then
        # The x86-64 tools can't run here; replace them with a link so every
        # SDK path (tools/HEXAGON_Tools/$want/...) finds the ARM64 tools.
        rm -rf "${HT:?}/$want"
        ln -s "$TOOLS_VERSION" "$HT/$want"
        echo "linked HEXAGON_Tools/$want -> $TOOLS_VERSION"
    fi
fi

say "4. links"
ln -sfn "Hexagon_SDK/$SDK_VERSION/libs/run_main_on_hexagon/ship/UbuntuARM_aarch64/run_main_on_hexagon" "$ROOT/run_main_on_hexagon"
ln -sfn "Hexagon_SDK/$SDK_VERSION/libs/run_main_on_hexagon/ship/hexagon_toolv19_v75/librun_main_on_hexagon_skel.so" "$ROOT/librun_main_on_hexagon_skel.so"
ln -sfn "../Hexagon_SDK/$SDK_VERSION/docs" "$ROOT/docs/docs"
echo "run_main_on_hexagon, librun_main_on_hexagon_skel.so, docs/docs"

say "5. check"
"$HT/$want/Tools/bin/hexagon-clang" --version | head -1
if [ -f "$SDK/addons/compute/libs/userdma/utils_lib/src/dma_utils.c" ]; then
    echo "userdma library: present (lesson 6 and hexdma.h will build)"
else
    echo "userdma library: NOT in this SDK ($SDK/addons/compute)."
    echo "  Lesson 6 (06-dma) and hexdma.h need it; make check skips lesson 6 without it."
    echo "  Install the SDK's compute add-on there, or pass UDMA=/path/to/userdma/utils_lib to make."
fi
echo
echo "Done. Next: make 00-hello-run"
