#!/usr/bin/env bash
# Re-record assets/cluster.gif and the Cluster Plan screenshots from
# assets/cluster.tape, against the demo cluster in assets/cluster-demo.toml.
#
# Needs: vhs (brew install vhs). Run from the repository root:
#   scripts/record_cluster_demo.sh
set -euo pipefail

REPO="$PWD"
[ -f assets/cluster.tape ] || { echo "run from the repository root" >&2; exit 1; }
command -v vhs >/dev/null || { echo "vhs not found: brew install vhs" >&2; exit 1; }

# The tape runs `llmfit` from PATH, so put the dev build first.
cargo build -q -p llmfit
export PATH="$REPO/target/debug:$PATH"

# VHS writes its outputs relative to the working directory. Run it in a temp
# directory with the tape and fixture, then move the results into assets/.
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cp assets/cluster.tape assets/cluster-demo.toml "$WORK/"
(cd "$WORK" && vhs cluster.tape)

# The `cluster place` screenshots: plain CLI runs, same fixture. Only the
# screenshots are kept; VHS needs a GIF output to run at all.
cp assets/cluster-place.tape "$WORK/"
(cd "$WORK" && vhs cluster-place.tape)
cp "$WORK/cluster-place.png" "$WORK/cluster-place-fleet.png" assets/

# Several models on the TUI page.
cp assets/cluster-place-tui.tape "$WORK/"
(cd "$WORK" && vhs cluster-place-tui.tape)
# Cropped to the Cluster Plan panel: the bar above it shows the recording
# machine's own hardware, which says nothing about the cluster. ffmpeg is
# already there, since VHS needs it.
ffmpeg -loglevel error -y -i "$WORK/cluster-place-tui.png" \
  -vf "crop=1520:700:20:95" assets/cluster-place-tui.png

# The page recordings are cropped the same way, keeping the key bar under
# the panel.
CROP="crop=1520:750:20:95"
for shot in cluster-plan cluster-plan-empty cluster-plan-picker cluster-plan-several \
  cluster-replicas cluster-replicas-4bit; do
  ffmpeg -loglevel error -y -i "$WORK/$shot.png" -vf "$CROP" "assets/$shot.png"
done
ffmpeg -loglevel error -y -i "$WORK/cluster.gif" \
  -vf "$CROP,split[a][b];[a]palettegen[p];[b][p]paletteuse" assets/cluster.gif
ls -la assets/cluster.gif assets/cluster-plan*.png assets/cluster-replicas*.png
