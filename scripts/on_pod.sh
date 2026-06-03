#!/usr/bin/env bash
# Запускать НА ПОДЕ (from_laptop.sh дергает сам; руками — только для отладки).
#
#   bash scripts/on_pod.sh --setup-only   # venv + pip
#   bash scripts/on_pod.sh                # tensorboard + train + upload + stop
set -euo pipefail
if [[ ! -d /workspace/dl-pet ]]; then
  echo "[on_pod] /workspace/dl-pet not found."
  echo "[on_pod] This script must run on the RunPod machine via SSH."
  echo "[on_pod] Start from local machine: ./scripts/on_laptop.sh"
  exit 1
fi
cd /workspace/dl-pet

# Defaults for RunPod; can be overridden from outside.
export DATASET_DIR="${DATASET_DIR:-/workspace/data/carvana}"
export OUTPUT_DIR="${OUTPUT_DIR:-/workspace/data/carvana/output}"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-/workspace/dl-pet/runs}"

install_editor() {
  command -v nano >/dev/null 2>&1 && return 0
  command -v vim >/dev/null 2>&1 && return 0
  if command -v apt-get >/dev/null 2>&1; then
    echo "[on_pod] setup: installing nano (no editor on image)"
    DEBIAN_FRONTEND=noninteractive apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq nano
  else
    echo "[on_pod] setup: no nano/vim and no apt-get — edit files on laptop, sync with on_laptop.sh"
  fi
}

install_rsync() {
  command -v rsync >/dev/null 2>&1 && return 0
  if command -v apt-get >/dev/null 2>&1; then
    echo "[on_pod] setup: installing rsync"
    DEBIAN_FRONTEND=noninteractive apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq rsync
  else
    echo "[on_pod] setup: rsync unavailable and apt-get missing"
  fi
}

setup() {
  install_editor
  install_rsync
  echo "[on_pod] setup: prepare venv"
  [[ -d .venv ]] || python3 -m venv .venv
  # shellcheck source=/dev/null
  source .venv/bin/activate
  local req_hash_file=".venv/requirements.sha256"
  local current_req_hash
  current_req_hash="$(sha256sum requirements.txt | awk '{print $1}')"

  if [[ -f "$req_hash_file" ]] && [[ "$(cat "$req_hash_file")" == "$current_req_hash" ]]; then
    echo "[on_pod] setup: requirements unchanged, skip pip install"
  else
    echo "[on_pod] setup: install requirements (this can take a while)"
    pip install -r requirements.txt
    echo "$current_req_hash" > "$req_hash_file"
  fi
  echo "[on_pod] setup: done"
  # python download_carvana.py --out /workspace/data/carvana
}

if [[ "${1:-}" == "--setup-only" ]]; then
  setup
  exit 0
fi

setup
tensorboard --logdir runs/tensorboard --host 0.0.0.0 --port 6006 > tb.log 2>&1 &
python train.py

if command -v rclone >/dev/null 2>&1; then
  rclone copy runs/ "remote:my-bucket/dl-pet/runs/$(date +%Y%m%d_%H%M)" --progress
fi

if command -v runpodctl >/dev/null 2>&1 && [[ -n "${RUNPOD_POD_ID:-}" ]]; then
  runpodctl stop pod "$RUNPOD_POD_ID"
fi
