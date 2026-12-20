#!/usr/bin/env bash
# Pull Frigate event metadata and a stratified sample of snapshots over SSH.
#
# Usage:  scripts/fetch_frigate.sh [TOTAL] [OUT_DIR]
#   FRIGATE_SSH=user@nvr-host scripts/fetch_frigate.sh 400 data/frames
#
# FRIGATE_SSH is read from the environment or a gitignored .env file.
# Frigate's internal API (port 5000) is reached from inside the container, so
# no credentials are needed. Output stays under data/ (gitignored).
set -euo pipefail

cd "$(dirname "$0")/.."
[[ -f .env ]] && set -a && source .env && set +a
: "${FRIGATE_SSH:?set FRIGATE_SSH=user@host (env or .env)}"

TOTAL="${1:-400}"
OUT="${2:-data/frames}"
EVENTS="data/events.json"
API="http://127.0.0.1:5000/api"
mkdir -p "$OUT" data

echo ">> fetching event metadata"
ssh -o BatchMode=yes "$FRIGATE_SSH" \
  "docker exec frigate curl -sf '${API}/events?has_snapshot=1&limit=100000'" > "$EVENTS"

echo ">> sampling ${TOTAL} events"
vlm-distill-sample "$EVENTS" -n "$TOTAL" --summary > data/sample_ids.txt

# Skip ids already on disk so re-runs only fetch what's missing.
todo="$(while read -r id; do [[ -s "${OUT}/${id}.jpg" ]] || echo "$id"; done < data/sample_ids.txt)"
n_todo="$(printf '%s' "$todo" | grep -c . || true)"
echo ">> fetching ${n_todo} snapshots (bbox and timestamp overlays off)"

# One SSH session: the remote loop writes each JPEG into a tar stream.
printf '%s\n' "$todo" | ssh -o BatchMode=yes "$FRIGATE_SSH" "
  set -e; tmp=\$(mktemp -d); trap 'rm -rf \$tmp' EXIT
  while read -r id; do
    [ -n \"\$id\" ] || continue
    docker exec frigate curl -sf \
      \"${API}/events/\${id}/snapshot.jpg?bbox=0&timestamp=0&quality=95\" \
      > \"\$tmp/\${id}.jpg\" || rm -f \"\$tmp/\${id}.jpg\"
  done
  tar -C \"\$tmp\" -cf - ."  | tar -C "$OUT" -xf -

echo ">> $(find "$OUT" -name '*.jpg' | wc -l | tr -d ' ') snapshots in ${OUT}/"
