#!/usr/bin/env bash
# One-time: creates /opt/modulos-classifier/.env on the VPS (mode 600, root) if it does not exist.
#
# Copies ONLY the AI_GATEWAY_API_KEY= line from an env file that already lives on the host, then adds
# the cost caps. The key never leaves the host and is never printed: grep writes straight into the
# new file, and the script reports only "copied" or "not found".
#
# Usage: deploy/init_env.sh [source env file on the host]   (default /opt/cherry-ingest/app.env)
#        DEPLOY_HOST / DEPLOY_KEY override the host and ssh key, as in deploy.sh.
set -euo pipefail

HOST="${DEPLOY_HOST:-root@147.93.57.241}"
KEY="${DEPLOY_KEY:-$HOME/.ssh/cherry_deploy_ed25519}"
SOURCE="${1:-/opt/cherry-ingest/app.env}"

# The source path goes over as a quoted argument, never spliced into the remote script.
ssh -i "$KEY" -o IdentitiesOnly=yes "$HOST" "bash -s -- $(printf '%q' "$SOURCE")" <<'REMOTE'
set -euo pipefail
src="$1"
dir=/opt/modulos-classifier
dest="${dir}/.env"

candidates() {
  echo "Env files on this host that define AI_GATEWAY_API_KEY (names only):" >&2
  grep -l AI_GATEWAY_API_KEY /opt/*/app.env /opt/*/.env 2>/dev/null >&2 || echo "  (none found)" >&2
}

if [[ -e "$dest" ]]; then
  echo "${dest} already exists: left unchanged"
  exit 0
fi
if [[ ! -f "$src" ]]; then
  echo "source env file not found: ${src}" >&2
  candidates
  echo "Re-run with the right file: deploy/init_env.sh <path on host>" >&2
  exit 1
fi

install -d -m 0755 -o root -g root "$dir"
umask 077
tmp="$(mktemp "${dir}/.env.XXXXXX")"
trap 'rm -f "$tmp"' EXIT
if grep -m 1 -E '^AI_GATEWAY_API_KEY=.+' "$src" > "$tmp"; then
  echo "AI_GATEWAY_API_KEY: copied"
else
  echo "AI_GATEWAY_API_KEY: not found in ${src}" >&2
  candidates
  exit 1
fi
printf '%s\n' "COST_CAP_USD_PER_DAY=1" "SANDBOX_CLASSIFICATIONS_PER_DAY=30" >> "$tmp"
chown root:root "$tmp"
chmod 600 "$tmp"
mv "$tmp" "$dest"
trap - EXIT
echo "created ${dest} (mode 600, root)"
REMOTE
