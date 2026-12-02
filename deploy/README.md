# Deploying the classifier

One Docker container on the VPS (`127.0.0.1:8791`), behind the host nginx that already serves
`liviustefanluca.cloud`. The app serves everything under `/modulos/` itself, so nginx proxies paths
unchanged.

| What | URL |
|---|---|
| Swagger UI | https://liviustefanluca.cloud/modulos/api/docs |
| OpenAPI | https://liviustefanluca.cloud/modulos/api/openapi.json |
| MCP (streamable HTTP) | https://liviustefanluca.cloud/modulos/mcp |
| Health | https://liviustefanluca.cloud/modulos/healthz |

`/modulos` redirects to the Swagger UI. The MCP endpoint answers on `/modulos/mcp` directly (no
redirect, so POSTs work with every client); `/modulos/mcp/` works too.

## Files

| File | Role |
|---|---|
| `Dockerfile` | python:3.13-slim, uid 10001, dependencies from `pyproject.toml`, runs from source |
| `compose.yml` | service `classifier`, read-only root, `/data` volume (SQLite + Jev cache), `DEMO=1` |
| `nginx/snippets/modulos-classifier.conf` | `/modulos/*` locations, installed to `/etc/nginx/snippets/lsl-apps/` |
| `nginx/conf.d/modulos-classifier.conf` | `limit_req_zone modulos_api` (5 r/s per IP), installed to `/etc/nginx/conf.d/` |
| `deploy.sh` | rsync, compose up, nginx install with rollback, health check |
| `init_env.sh` | one-time creation of `/opt/modulos-classifier/.env` |

## One-time setup

1. Create the env file on the host. It copies only the `AI_GATEWAY_API_KEY=` line from an env file
   that is already on the VPS (default `/opt/cherry-ingest/app.env`) and adds the cost caps; the key
   is never printed or copied to the laptop.

   ```sh
   deploy/init_env.sh                       # or: deploy/init_env.sh /opt/<other>/app.env
   ```

   If the source file is missing, it lists the env files on the host that define the key (names
   only). The result is `/opt/modulos-classifier/.env`, mode 600, root-owned:

   ```
   AI_GATEWAY_API_KEY=...
   COST_CAP_USD_PER_DAY=1
   SANDBOX_CLASSIFICATIONS_PER_DAY=30
   ```

2. Make the site include app snippets. Add this line to the portfolio snippet
   (`/etc/nginx/snippets/portfolio.conf`, owned by the portfolio repo's `tools/nginx/`):

   ```nginx
   include /etc/nginx/snippets/lsl-apps/*.conf;
   ```

   `deploy.sh` reports whether the include is present. Until it is, the snippet is installed but
   not served.

## Deploy

```sh
deploy/deploy.sh          # DEPLOY_HOST / DEPLOY_KEY override root@147.93.57.241 and the ssh key
```

It refuses to run without the `.env`, syncs the repo to `/opt/modulos-classifier/src/` (no `.venv`,
`.git`, databases, eval caches or `.env`), runs
`docker compose -f /opt/modulos-classifier/src/deploy/compose.yml -p modulos-classifier up -d --build`,
installs the nginx files only if they changed (`nginx -t`, reload, previous files restored on
failure), waits for `http://127.0.0.1:8791/modulos/healthz` and prints the public URLs.

## Operate

```sh
ssh root@147.93.57.241
cd /opt/modulos-classifier/src
docker compose -f deploy/compose.yml -p modulos-classifier ps
docker compose -f deploy/compose.yml -p modulos-classifier logs -f --tail 100 classifier   # JSON lines
curl -s http://127.0.0.1:8791/modulos/healthz
```

Logs are one JSON object per line. Request bodies, the API key and query strings are never logged.
The database and the Jev answer cache live in the `modulos-classifier_classifier-data` volume.

## Roll back / remove

```sh
ssh root@147.93.57.241
docker compose -f /opt/modulos-classifier/src/deploy/compose.yml -p modulos-classifier down
rm /etc/nginx/snippets/lsl-apps/modulos-classifier.conf /etc/nginx/conf.d/modulos-classifier.conf
nginx -t && systemctl reload nginx
```

`down` keeps the data volume; add `-v` to delete it (demo data only, but the audit trail goes too).
To go back to an earlier version instead, check it out locally and run `deploy/deploy.sh` again.

## Run locally

```sh
DEMO=1 .venv/bin/uvicorn classifier.app:create_app --factory --port 8791 --reload
```

`classifier.app` has no module-level `app` (importing it must not open a database), so uvicorn needs
`--factory`. The Makefile's `run` target still points at `classifier.app:app` and needs the same
change. Run one worker only: the SQLite connection and the budget reservations live in one process.
