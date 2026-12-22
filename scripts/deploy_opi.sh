#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <user@orangepi-host> [remote-dir]"
    echo "Example: $0 voltforge@192.168.0.51 ~/ironwooda"
    exit 1
fi

HOST="$1"
REMOTE_DIR="${2:-~/ironwooda}"
SSH_OPTS="${SSH_OPTS:--i ~/.ssh/thor_key}"

echo "Syncing ironwooda to ${HOST}:${REMOTE_DIR} ..."
rsync -avz --delete \
    -e "ssh ${SSH_OPTS}" \
    --exclude 'target/' \
    --exclude 'book/book/' \
    --exclude '.git/' \
    ./ "${HOST}:${REMOTE_DIR}/"

echo "Building and running mali_probe + matmul benchmark on ${HOST} ..."
ssh ${SSH_OPTS} "${HOST}" "cd ${REMOTE_DIR} && RUSTFLAGS='-D warnings' cargo test --all-targets && cargo run --release --example mali_probe && cargo run --release --example matmul"
