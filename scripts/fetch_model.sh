#!/usr/bin/env bash
# Fetch the Unitree Go1 model from google-deepmind/mujoco_menagerie at a pinned commit.
# Only the unitree_go1/ directory is checked out (sparse). The model and its meshes are NOT
# redistributed here; they are licensed BSD-3-Clause by Unitree Robotics
# (see third_party/mujoco_menagerie/unitree_go1/LICENSE after fetching).
set -euo pipefail

REPO_URL="https://github.com/google-deepmind/mujoco_menagerie"
COMMIT="526cc497b73413ecd990200b926be9357c6e6b26"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${MENAGERIE_DIR:-$ROOT/third_party/mujoco_menagerie}"

if [ -d "$DEST/.git" ] && [ "$(git -C "$DEST" rev-parse HEAD)" = "$COMMIT" ]; then
  echo "mujoco_menagerie already at $COMMIT in $DEST"
  exit 0
fi

rm -rf "$DEST"
mkdir -p "$DEST"
git -C "$DEST" init -q
git -C "$DEST" remote add origin "$REPO_URL"
git -C "$DEST" sparse-checkout set unitree_go1
git -C "$DEST" fetch -q --depth 1 --filter=blob:none origin "$COMMIT"
git -C "$DEST" checkout -q FETCH_HEAD
echo "fetched mujoco_menagerie/unitree_go1 $COMMIT into $DEST"
