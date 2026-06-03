#!/usr/bin/env bash
# Run on your laptop: copy dataset to pod only once.
#
# Required env:
#   POD_HOST, POD_PORT
#
# Optional env:
#   SSH_KEY                 default: ~/.ssh/id_ed25519
#   LOCAL_DATASET_DIR       local dataset directory (if empty -> skip)
#   REMOTE_DATASET_DIR      default: /workspace/data/carvana
#   DATASET_READY_MARKER    default: .ready
set -euo pipefail

if [[ -z "${LOCAL_DATASET_DIR:-}" ]]; then
  echo "Skip dataset sync: set LOCAL_DATASET_DIR to enable first-time upload."
  exit 0
fi

: "${POD_HOST:?export POD_HOST}"
: "${POD_PORT:?export POD_PORT}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
REMOTE="root@${POD_HOST}"
SSH_OPTS=(-p "$POD_PORT" -i "$SSH_KEY" -o StrictHostKeyChecking=no)
SCP_OPTS=(-P "$POD_PORT" -i "$SSH_KEY" -o StrictHostKeyChecking=no)

REMOTE_DATASET_DIR="${REMOTE_DATASET_DIR:-/workspace/data/carvana}"
DATASET_READY_MARKER="${DATASET_READY_MARKER:-.ready}"
REMOTE_MARKER_PATH="${REMOTE_DATASET_DIR}/${DATASET_READY_MARKER}"

if [[ ! -d "${LOCAL_DATASET_DIR}" ]]; then
  echo "LOCAL_DATASET_DIR does not exist: ${LOCAL_DATASET_DIR}" >&2
  exit 1
fi

if ssh "${SSH_OPTS[@]}" "$REMOTE" "test -f '${REMOTE_MARKER_PATH}'"; then
  echo "Dataset already exists on pod (${REMOTE_MARKER_PATH}), skipping upload."
  exit 0
fi

ssh "${SSH_OPTS[@]}" "$REMOTE" "mkdir -p '${REMOTE_DATASET_DIR}'"

tmp_zip="$(mktemp /tmp/dataset_sync_XXXXXX.zip)"
remote_zip="/tmp/dataset_sync.zip"
trap 'rm -f "$tmp_zip"' EXIT

echo "Packing dataset to zip: ${tmp_zip}"
LOCAL_DATASET_DIR="$LOCAL_DATASET_DIR" TMP_ZIP="$tmp_zip" python - <<'PY'
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

src = Path(os.environ["LOCAL_DATASET_DIR"]).resolve()
dst = Path(os.environ["TMP_ZIP"]).resolve()

with ZipFile(dst, "w", compression=ZIP_DEFLATED) as zf:
    for p in src.rglob("*"):
        if p.is_file():
            zf.write(p, arcname=p.relative_to(src))
print(f"Packed {src} -> {dst}")
PY

echo "Copying zip to pod: ${remote_zip}"
scp "${SCP_OPTS[@]}" "$tmp_zip" "${REMOTE}:${remote_zip}"

echo "Unpacking zip on pod into: ${REMOTE_DATASET_DIR}"
ssh "${SSH_OPTS[@]}" "$REMOTE" \
  "REMOTE_ZIP='${remote_zip}' REMOTE_DATASET_DIR='${REMOTE_DATASET_DIR}' python3 - <<'PY'
import os
from pathlib import Path
from zipfile import ZipFile

zip_path = Path(os.environ['REMOTE_ZIP'])
out_dir = Path(os.environ['REMOTE_DATASET_DIR'])
out_dir.mkdir(parents=True, exist_ok=True)

with ZipFile(zip_path, 'r') as zf:
    zf.extractall(out_dir)
zip_path.unlink(missing_ok=True)
print(f'Unpacked to {out_dir}')
PY"

ssh "${SSH_OPTS[@]}" "$REMOTE" "touch '${REMOTE_MARKER_PATH}'"
echo "Dataset synced and marker created: ${REMOTE_MARKER_PATH}"
