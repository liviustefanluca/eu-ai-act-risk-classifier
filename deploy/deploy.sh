#!/usr/bin/env bash
# Deploys the classifier to the VPS:
#   1. refuse to continue unless /opt/modulos-classifier/.env exists (create it with deploy/init_env.sh)
#   2. rsync the repo to /opt/modulos-classifier/src/
#   3. docker compose up -d --build (container on 127.0.0.1:8791)
#   4. install the nginx snippet + conf.d file (only if changed), nginx -t, reload;
#      restore the previous files if the test fails
#   5. wait for the local health check and print the public URLs
#
# The snippet only takes effect once the portfolio snippet (/etc/nginx/snippets/portfolio.conf) has:
#   include /etc/nginx/snippets/lsl-apps/*.conf;
#
# Usage: deploy/deploy.sh   (DEPLOY_HOST overrides root@147.93.57.241, DEPLOY_KEY the ssh key)
set -euo pipefail

HOST="${DEPLOY_HOST:-root@147.93.57.241}"
KEY="${DEPLOY_KEY:-$HOME/.ssh/cherry_deploy_ed25519}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SSH=(ssh -i "$KEY" -o IdentitiesOnly=yes "$HOST")
BASE=/opt/modulos-classifier
PUBLIC=https://liviustefanluca.cloud

log() { printf '\n==> %s\n' "$*"; }

log "Checking ${HOST}:${BASE}/.env"
if ! "${SSH[@]}" "test -f ${BASE}/.env"; then
  echo "${BASE}/.env is missing on ${HOST}." >&2
  echo "Create it once with: deploy/init_env.sh [source env file on the host]" >&2
  exit 1
fi

log "Syncing source to ${HOST}:${BASE}/src/"
"${SSH[@]}" "mkdir -p ${BASE}/src"
rsync -az --delete \
  --exclude '.venv/' --exclude '.git/' --exclude '__pycache__/' --exclude '*.db' --exclude '*.db-*' \
  --exclude 'evals/.cache/' --exclude 'evals/results/' --exclude '.env' --exclude '.DS_Store' \
  --exclude '.pytest_cache/' --exclude '.ruff_cache/' --exclude '.coverage' --exclude '*.egg-info/' \
  -e "ssh -i $KEY -o IdentitiesOnly=yes" \
  "$ROOT/" "$HOST:${BASE}/src/"

log "Building and starting the container"
"${SSH[@]}" "docker compose -f ${BASE}/src/deploy/compose.yml -p modulos-classifier up -d --build"

log "Installing nginx files (if changed) and reloading nginx"
"${SSH[@]}" "bash -s" <<'REMOTE'
set -euo pipefail
src=/opt/modulos-classifier/src/deploy/nginx
declare -A targets=(
  ["${src}/snippets/modulos-classifier.conf"]=/etc/nginx/snippets/lsl-apps/modulos-classifier.conf
  ["${src}/conf.d/modulos-classifier.conf"]=/etc/nginx/conf.d/modulos-classifier.conf
)
backup="$(mktemp -d /tmp/modulos-nginx.XXXXXX)"
changed=0
for from in "${!targets[@]}"; do
  to="${targets[$from]}"
  if [[ -f "$to" ]] && cmp -s "$from" "$to"; then continue; fi
  mkdir -p "$(dirname "$to")"
  if [[ -f "$to" ]]; then cp -p "$to" "${backup}/$(basename "$(dirname "$to")")-$(basename "$to")"; fi
  install -m 0644 "$from" "$to"
  echo "updated $to"
  changed=1
done
if [[ "$changed" == 1 ]]; then
  if nginx -t; then
    systemctl reload nginx
    echo "nginx reloaded"
  else
    echo "nginx -t failed: restoring previous files" >&2
    for from in "${!targets[@]}"; do
      to="${targets[$from]}"
      saved="${backup}/$(basename "$(dirname "$to")")-$(basename "$to")"
      if [[ -f "$saved" ]]; then cp -p "$saved" "$to"; else rm -f "$to"; fi
    done
    if nginx -t; then systemctl reload nginx; fi
    rm -rf "$backup"
    exit 1
  fi
else
  echo "nginx files unchanged"
fi
rm -rf "$backup"
if grep -q "snippets/lsl-apps/" /etc/nginx/snippets/portfolio.conf 2>/dev/null; then
  echo "portfolio include of lsl-apps: present"
else
  echo "portfolio include of lsl-apps: MISSING (add 'include /etc/nginx/snippets/lsl-apps/*.conf;' to portfolio.conf)"
fi
REMOTE

log "Waiting for the health check"
"${SSH[@]}" "bash -s" <<'REMOTE'
set -euo pipefail
for _ in $(seq 1 30); do
  if body="$(curl -fsS --max-time 4 http://127.0.0.1:8791/modulos/healthz 2>/dev/null)"; then
    echo "healthy: ${body}"
    exit 0
  fi
  sleep 2
done
echo "health check failed after 60s; last logs:" >&2
docker compose -f /opt/modulos-classifier/src/deploy/compose.yml -p modulos-classifier logs --tail 50 classifier >&2 || true
exit 1
REMOTE

log "Done"
cat <<EOF
Swagger UI: ${PUBLIC}/modulos/api/docs
OpenAPI:    ${PUBLIC}/modulos/api/openapi.json
MCP:        ${PUBLIC}/modulos/mcp
Health:     ${PUBLIC}/modulos/healthz
EOF
