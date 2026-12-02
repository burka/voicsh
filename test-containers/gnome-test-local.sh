#!/bin/bash
# Run the GNOME indicator scenarios (gnome/session.sh) against this host's
# gnome-shell, headless and sandboxed; no Docker needed.
#
# Usage: gnome-test-local.sh [voicsh-binary]   (default: target/debug/voicsh)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
OUT="$HERE/gnome-output"

rm -rf "$OUT"
exec "$HERE/gnome/session.sh" "$REPO/gnome/voicsh@voic.sh" "${1:-$REPO/target/debug/voicsh}" "$OUT"
