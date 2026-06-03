#!/usr/bin/env bash
# Запускать НА СВОЁМ КОМПЕ: залить код на под и стартовать обучение.
#
#   export POD_HOST=213.x.x.x POD_PORT=40041
#   ./scripts/from_laptop.sh
#   ./scripts/from_laptop.sh --tensorboard
set -euo pipefail

: "${POD_HOST:?export POD_HOST}"
: "${POD_PORT:?export POD_PORT}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
REMOTE="root@${POD_HOST}"
SSH_OPTS=(-p "$POD_PORT" -i "$SSH_KEY" -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15)

WITH_TB=false
[[ "${1:-}" == "--tensorboard" ]] && WITH_TB=true

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
echo "[on_laptop] Stage 1/4: prepare remote directory"
ssh "${SSH_OPTS[@]}" "$REMOTE" "mkdir -p /workspace/dl-pet"

has_local_rsync=false
has_remote_rsync=false
command -v rsync >/dev/null 2>&1 && has_local_rsync=true
ssh "${SSH_OPTS[@]}" "$REMOTE" "command -v rsync >/dev/null 2>&1" && has_remote_rsync=true || true

if [[ "$has_local_rsync" == true && "$has_remote_rsync" == false ]]; then
  echo "[on_laptop] Stage 2/4: rsync missing on pod, trying to install"
  ssh "${SSH_OPTS[@]}" "$REMOTE" \
    "if command -v apt-get >/dev/null 2>&1; then DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq rsync; fi"
  ssh "${SSH_OPTS[@]}" "$REMOTE" "command -v rsync >/dev/null 2>&1" && has_remote_rsync=true || true
fi

if [[ "$has_local_rsync" == true && "$has_remote_rsync" == true ]]; then
  echo "[on_laptop] Stage 2/4: code sync mode rsync"
  rsync -rltvz --delete --no-owner --no-group \
    --exclude '.git' --exclude '__pycache__' --exclude '.venv' \
    -e "ssh ${SSH_OPTS[*]}" \
    "${REPO_ROOT}/" "${REMOTE}:/workspace/dl-pet/"
else
  echo "[on_laptop] Stage 2/4: code sync mode tar over ssh (rsync missing)"
  tar -C "${REPO_ROOT}" \
    --exclude='.git' \
    --exclude='__pycache__' \
    --exclude='.venv' \
    -cf - . | ssh "${SSH_OPTS[@]}" "$REMOTE" "tar -C /workspace/dl-pet --no-same-owner -xf -"
fi

# Optional first-time dataset sync (set LOCAL_DATASET_DIR to enable).
echo "[on_laptop] Stage 3/4: dataset sync"
bash "${REPO_ROOT}/scripts/sync_dataset_first_run.sh"

echo "[on_laptop] Stage 4/4: remote setup and train start"
ssh "${SSH_OPTS[@]}" "$REMOTE" 'bash /workspace/dl-pet/scripts/on_pod.sh --setup-only'

ssh "${SSH_OPTS[@]}" "$REMOTE" \
  'cd /workspace/dl-pet && nohup bash scripts/on_pod.sh > train.log 2>&1 &'

echo "Обучение на поде. Логи: ssh -p $POD_PORT root@$POD_HOST 'tail -f /workspace/dl-pet/train.log'"

if $WITH_TB; then
  ssh -f -N "${SSH_OPTS[@]}" -L 6006:127.0.0.1:6006 "$REMOTE"
  echo "TensorBoard: http://127.0.0.1:6006"
fi
