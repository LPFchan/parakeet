#!/bin/sh
set -eu

if [ "$(uname -s)" != "Darwin" ]; then
    echo "scripts/ci.sh: macOS is required to build and test Parakeet (found $(uname -s))." >&2
    exit 1
fi

root=$(cd "$(dirname "$0")/.." && pwd)
(cd "$root/app" && swift test)
(cd "$root/app" && swift build)
