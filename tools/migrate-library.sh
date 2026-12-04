#!/bin/sh
set -eu
root="${1:-library}"
umask 077
mkdir -p "$root/Authoring"
if [ -d "$root/Generated" ]; then
    if [ -e "$root/Authoring/LegacyExports" ]; then
        echo "Authoring/LegacyExports already exists; move Generated manually" >&2
        exit 1
    fi
    mv "$root/Generated" "$root/Authoring/LegacyExports"
fi
mkdir -p "$root/Authoring/Exports"
printf '%s\n' "Raw, Processed, Models and State unchanged; old generated notes preserved in Authoring/LegacyExports."
