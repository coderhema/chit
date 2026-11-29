#!/usr/bin/env bash
# Run INSIDE the Sprite, from the Chit checkout (e.g. /home/sprite/chit).
# Registers Chit as a Sprite service: started on boot, restarted on crash, and
# woken by HTTP requests to the Sprite URL (Telegram webhooks).
set -euo pipefail
cd "$(dirname "$0")/.."
APP_DIR="$(pwd)"

if [[ ! -f .env ]]; then
  echo "Missing $APP_DIR/.env (copy .env.example and fill in the connector URLs)." >&2
  exit 1
fi
if grep -Eq '^(LLM_API_KEY|GITHUB_TOKEN|PINECONE_API_KEY|TYPESAFE_API_KEY|APIFY_API_KEY)=.+' .env; then
  echo "Refusing to start: provider keys belong in Sprites connectors, not in .env." >&2
  exit 1
fi

python3 -m unittest discover -s tests -t . -q

if sprite-env services get chit >/dev/null 2>&1; then
  sprite-env services delete chit
fi
sprite-env services create chit \
  --cmd python3 \
  --args "-m,chit.server" \
  --dir "$APP_DIR" \
  --env "PORT=8080,PYTHONUNBUFFERED=1" \
  --http-port 8080 \
  --duration 10s

curl -fsS localhost:8080/health && echo
echo "Chit service is running. Logs: tail -f /.sprite/logs/services/chit.log"
