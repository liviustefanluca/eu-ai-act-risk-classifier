# EU AI Act classifier. Build from the repo root: docker build -f deploy/Dockerfile .
#
# The app runs from source, not as an installed package: classifier/questions.py and policy.py read
# legal/ai_act.yaml and policy.yaml relative to the source tree, which an installed wheel would not
# carry. So only the dependency list is installed, read straight from pyproject.toml with tomllib
# (no build backend, no copy of the package in site-packages), and the source is copied next to it.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DB_PATH=/data/classifier.db

RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin app

WORKDIR /app

# Dependencies first, so editing the source does not reinstall them.
COPY pyproject.toml ./
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml','rb'))['project']['dependencies']))" \
      > /tmp/requirements.txt \
 && pip install --no-cache-dir -r /tmp/requirements.txt \
 && rm /tmp/requirements.txt

COPY policy.yaml ./
COPY legal/ ./legal/
COPY classifier/ ./classifier/

# /data holds the SQLite database and the Jev answer cache. Creating it here, owned by the app user,
# lets a fresh named volume inherit that ownership on first mount.
RUN mkdir -p /data && chown app:app /data

USER 10001:10001
EXPOSE 8791
VOLUME ["/data"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8791/modulos/healthz', timeout=4).status == 200 else 1)"]

# Factory mode: classifier.app has no module-level app, so importing it opens no database.
# One worker: the SQLite connection and the budget reservations live in one process.
CMD ["uvicorn", "classifier.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8791", "--proxy-headers", "--forwarded-allow-ips", "*"]
