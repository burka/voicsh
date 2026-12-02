#!/bin/bash
# Run the GNOME indicator scenarios (gnome/session.sh) in a Docker GNOME
# Shell image, for machines without GNOME or to try another GNOME release.
#
# Usage: gnome-test.sh [voicsh-binary]   (default: target/debug/voicsh)
# Image: GNOME_TEST_IMAGE (default below). The binary runs inside the image,
# so it must be built against a glibc no newer than the image's.
set -euo pipefail

IMAGE="${GNOME_TEST_IMAGE:-ghcr.io/ddterm/gnome-shell-image/fedora-44}"
LOGIND_TIMEOUT=30 # seconds for the container's systemd-logind
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
OUT="$HERE/gnome-output"
VOICSH="${1:-$REPO/target/debug/voicsh}"

die() {
    echo "error: $*" >&2
    exit 1
}

command -v docker >/dev/null 2>&1 \
    || die "docker not found. Install Docker (https://docs.docker.com/engine/install/) or run gnome-test-local.sh on a GNOME host."
docker info >/dev/null 2>&1 \
    || die "cannot talk to the Docker daemon. Start it (systemctl start docker) and check that your user may use it (docker group)."
[ -x "$VOICSH" ] || die "no voicsh binary at $VOICSH. Build one: cargo build --bin voicsh"

CID=""
cleanup() {
    if [ -n "$CID" ]; then docker rm -f "$CID" >/dev/null 2>&1 || true; fi # best effort: the container may already be gone
}
trap cleanup EXIT

echo "Pulling $IMAGE"
docker pull --quiet "$IMAGE" >/dev/null
# The image boots systemd, which provides the system bus GNOME Shell needs.
CID=$(docker run -d --tty --privileged "$IMAGE")

deadline=$((SECONDS + LOGIND_TIMEOUT))
until docker exec "$CID" busctl status org.freedesktop.login1 >/dev/null 2>&1; do
    [ "$SECONDS" -lt "$deadline" ] || die "systemd-logind did not start in the container within ${LOGIND_TIMEOUT}s. Check: docker logs $CID"
    sleep 0.2
done

docker exec "$CID" mkdir -p /voicsh-test
docker cp "$HERE/gnome" "$CID:/voicsh-test/gnome"
docker cp "$REPO/gnome/voicsh@voic.sh" "$CID:/voicsh-test/ext"
docker cp "$(realpath "$VOICSH")" "$CID:/voicsh-test/voicsh"

status=0
docker exec "$CID" /voicsh-test/gnome/session.sh /voicsh-test/ext /voicsh-test/voicsh /voicsh-test/out || status=$?

rm -rf "$OUT"
if docker cp "$CID:/voicsh-test/out" "$OUT" >/dev/null 2>&1; then
    echo "Container artifacts copied to $OUT"
else
    echo "warning: the run left no artifacts in the container to copy back" >&2
fi
exit "$status"
