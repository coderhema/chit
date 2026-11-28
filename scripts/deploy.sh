#!/usr/bin/env bash
# Run on a machine where `sprite login` has been done. Copies this checkout to the
# Sprite, installs the service, makes the URL public and registers the webhook.
#   scripts/deploy.sh chit            # sprite name (default: chit)
set -euo pipefail
SPRITE="${1:-chit}"
cd "$(dirname "$0")/.."

[[ -f .env ]] || { echo "Create .env from .env.example first." >&2; exit 1; }

echo "==> Preparing Mini App env (HMAC secret + public URL)"
python3 scripts/ensure-miniapp-env.py .env

echo "==> Copying code to sprite '$SPRITE'"
tar czf - --exclude=.git --exclude=__pycache__ . \
  | sprite exec -s "$SPRITE" --stdin -- bash -c 'mkdir -p ~/chit && tar xzf - -C ~/chit'

echo "==> Installing service"
sprite exec -s "$SPRITE" -- bash -lc 'cd ~/chit && bash scripts/setup-sprite.sh'

echo "==> Making the Sprite URL public (Telegram must reach /telegram; Chit checks the secret)"
sprite config update --url-auth public -s "$SPRITE"
URL="$(sprite info -s "$SPRITE" | awk '/^URL:/{print $2}')"
echo "Sprite URL: $URL"
if [[ -n "$URL" ]]; then
  python3 scripts/ensure-miniapp-env.py .env --url "$URL"
fi

echo "==> Registering Telegram webhook through the connector"
sprite exec -s "$SPRITE" -- bash -lc "cd ~/chit && python3 -m chit.admin set-webhook $URL"
echo "Done. Message your bot /status."
