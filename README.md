# Chit

**A coding agent that lives on a [Fly.io Sprite](https://fly.io/sprites/) and that you chat with on Telegram.**

You send Chit a message from your phone. It clones the repo onto its own Linux box,
reads the code, runs the real tests and makes changes. Then it sends you a **diff card**
with three buttons: **Approve** opens a GitHub pull request, **Reject** throws the change
away, **Full diff** shows every line. Nothing gets published unless you tap Approve.

Chit keeps **notes for each project** that survive the Sprite going to sleep. It reads them
back at the start of every task and adds to them at the end. Replies are kept to a few
plain lines so it works on mobile data. Telegram gets a typing indicator right away; greetings and short small talk use a faster model (`FAST_CHAT_MODEL`, default Poolside Laguna) so they don't wait on a reasoning model. Coding tasks still use the model chosen with `/model`.

Built for [Fly.io Hacksgiving 2026](https://fly.io/hacksgiving/) by someone who writes code
from a phone and a Chromebook.

## Talk normally, no commands needed

Slash commands are only shortcuts. Chit reads a normal message and picks the action:

| You type | Chit does |
| --- | --- |
| "hi", "thanks" | Fast reply on the small model, no memory lookup |
| "remember that my exam is Friday at 9" | Saves a clean note with the real date (Friday 4 December 2026 at 09:00 WAT) |
| "my sister lands on Tuesday" | Replies as normal; in the background it saves the fact and reacts ✍ |
| "when is my exam?" | Looks up your notes first, then answers from them |
| "what do you remember about me?" | Lists your notes |
| a pasted link | Fetches it with Apify and sums it up (owner only; guests get a polite note) |
| "are you online?", "which repos do you have?", "show me the diff" | Status, repos, latest diff |
| "fix the failing test in demo" | Coding task with tools, then a diff card with a Jev check |
| a new message while Chit is still writing | Drops the old chat reply and answers the latest message, using the earlier ones only as context. Coding jobs, approvals and diff cards keep running; a chat message during a coding job is answered as normal chat |

Routing uses cheap patterns first. If a message has a weak cue but no clear pattern, Jev
answers one `choice` question and Chit follows it only above 0.6 confidence. Auto-memory
uses a regex gate, then a Jev `noul` ("is this a durable personal fact?"), then the fast
model writes the note. Near-duplicates are skipped. Times use Africa/Lagos.

Chit talks in short, plain sentences. For anything technical it follows ASD-STE100
Simplified Technical English: one instruction per sentence, short sentences, active voice,
simple words, and numbered steps.

## Sponsor connectors

Each one is a Sprites connector, so its key stays in the gateway, never on the Sprite. Chit
finds them in the Sprite's gateway list on startup and on `/status`; if one isn't connected,
that feature says so and everything else keeps working.

| Connector | What Chit does with it |
| --- | --- |
| **TypeSafe AI (Jev)** | Every diff card gets a **Jev check**: one `POST /v1/systemone` call asks Jev typed questions about the diff (a `score` for risk, and yes/no `noul` probabilities for "matches the request", "adds tests" and "exposes a secret"). The card shows the numbers and Jev's confidence, and says "Look closely" when risk is high or a secret looks exposed. Jev is a decision model, not a chat model, so it gives calibrated numbers rather than prose. If Jev is slow or down, the card goes out without the check. |
| **Pinecone** | Semantic memory. `/remember <note>` embeds the note with Pinecone's hosted inference (`multilingual-e5-large`, 1024-d) and upserts it into the `chit` index under a namespace for that chat; `/recall <question>` finds notes by meaning. Project notes use one namespace per repo. Chit creates the index on first use if it's missing, and falls back to local notes if Pinecone fails. |
| **Apify** | `/read <url>` (owner) runs the [RAG Web Browser](https://apify.com/apify/rag-web-browser) Actor to fetch the page as Markdown, then the fast chat model summarizes it in a few bullets. |

## Try it

Message [@chit_your_bot](https://t.me/chit_your_bot) on Telegram.

The Sprite serves a public landing page at `GET /`. Health checks stay on `GET /health`.

If you're the owner, you get full access: any public repo, and Approve opens a real GitHub PR.

Anyone else is in **guest mode**. You can try the bundled `demo/` folder of this repo: Chit runs
the tests, proposes a fix, and sends a diff card. Approve shows a **simulated PR** (nothing is
pushed). Guests get a few tries per day.

## Guest mode

Set `GUEST_MODE=on` and `OWNER_CHAT_ID` to the owner's Telegram chat id (see `.env.example`).

| | Owner | Guest |
| --- | --- | --- |
| Repos | Any public GitHub repo | Only `coderhema/chit`, and only the `demo/` folder |
| Shell | Commands and tests in the cloned repo | Only `python3 -m unittest` in `demo/` |
| Approve | Opens a real GitHub PR | Shows a simulated PR with the diff; nothing is pushed |
| Memory | Owner project notes | Isolated per guest chat |
| Rate limit | None | `GUEST_DAILY_LIMIT` (default 3) per chat and `GUEST_GLOBAL_DAILY_LIMIT` (default 30) per day |

Turn `GUEST_MODE=off` to make the bot private again (owner only).


## Co-author credit

Every pull request Chit opens is committed by the GitHub connector's account (you), with a
`Co-authored-by: Chit <chit-your-bot@users.noreply.github.com>` trailer, and the PR body
ends with **Co-authored with Chit 🐥**. Guest simulated PRs show the same message; nothing
is pushed.

That default address isn't linked to any GitHub account, so GitHub lists "Chit" as a
co-author without an avatar. (The first default, `chit@users.noreply.github.com`, was the
legacy noreply address of an unrelated GitHub user called `chit`, so GitHub would have
credited a stranger.)

To show a real avatar, give Chit a GitHub identity (a free account, or a GitHub App's bot)
and set its login. Chit looks up the account ID through the GitHub connector and writes the
`ID+login@users.noreply.github.com` address itself, so the format is always right:

```
CHIT_COAUTHOR_GITHUB=chit-your-bot          # or my-app[bot] for a GitHub App
```

`CHIT_COAUTHOR_NAME` and `CHIT_COAUTHOR_EMAIL` still work if you prefer to set them by hand.

## Why a Sprite

- **A real computer that sleeps.** Chit runs `git clone`, `pytest` and `npm test` on its
  own disk (100 GB, kept between runs). When nobody is messaging it, the Sprite pauses
  and there is no compute bill. A Telegram webhook wakes it in about a second.
- **No secrets on the box.** Every outside API call (Telegram, the LLM, GitHub, Pinecone)
  goes through the [Sprites connector gateway](https://docs.fly.io/sprites/concepts/connectors).
  The tokens stay in the connectors. `/status` shows that no provider keys are in Chit's
  environment, and the commands Chit runs get an environment with token-like variables removed.
- **It stays awake while it works.** A Sprite [Tasks API](https://docs.fly.io/sprites/keeping-sprites-running)
  hold keeps it running until the job finishes, then lets it go back to sleep.

## Sprites connectors used

| Connector | Type | Used for |
| --- | --- | --- |
| **GitHub** | OAuth | Issues and pull requests through the REST API. The PR is built with the Git Data API (blobs, tree, commit, ref, pull), so `git push` and git credentials aren't needed |
| **Custom API: Telegram** | `url_path` auth, template `/bot{token}` | `sendMessage`, inline keyboards, `answerCallbackQuery`, `setWebhook` |
| **Custom API: NVIDIA NIM** | Bearer header | OpenAI-compatible chat with tool calling |
| **Pinecone** | API key | `/remember` and `/recall` per chat, and project notes per repo: `/embed` (hosted inference), `/indexes/<name>/vectors/upsert` and `/query` |
| **TypeSafeAI** | API key | Jev check on diff cards: `POST /v1/systemone` |
| **Apify** | API token | `/read <url>`: `POST /v2/actors/apify~rag-web-browser/runs`, poll `/v2/actor-runs/<id>`, read `/v2/datasets/<id>/items` |

`MEMORY_BACKEND=auto` (the default) uses Pinecone when its connector is present and a JSON
file on the Sprite's disk otherwise. `local` forces the file; `off` turns memory off.

## How it works

```
Telegram ──webhook──> https://<sprite>.sprites.app/telegram   (checks the secret header)
                          │  Sprite service "chit" (python3 -m chit.server, port 8080)
                          │  task hold while working
                          ▼
                     agent loop (NIM, tool calling)
                       ├─ clone_repo / list_files / read_file / search_code / write_file
                       ├─ run_command (tests on the Sprite)       ├─ remember / recall
                       ├─ propose_changes ──> diff card [Approve][Reject][Full diff]
                       └─ create_issue
                          │
            all outside calls ─> https://api.sprites.dev/v1/gateway/<provider>/<conn>/...
```

Only plain Python 3 standard library: no dependencies to install on the Sprite.

| File | Role |
| --- | --- |
| `chit/server.py` | Landing page at `/`, webhook, `/health` |
| `chit/app.py` | Telegram messages, buttons, diff cards |
| `chit/agent.py` | Tool loop, memory at the start and end of a task |
| `chit/tools.py` | Tools and proposals (approve / reject / full diff) |
| `chit/workspace.py` | Repos on disk, commands, PR through the Git Data API |
| `chit/clients.py` | Telegram, NIM, GitHub, Pinecone, Jev and Apify clients |
| `chit/memory.py` | Pinecone or local memory |
| `chit/jev_review.py` | Jev check on diff cards (TypeSafe AI) |
| `chit/reader.py` | `/read <url>` with Apify |
| `chit/sprite.py` | Tasks API hold |

## Setup on a Sprite

1. **Create the Sprite** (from any machine logged in with `sprite login`):
   ```bash
   sprite create chit --label chit --skip-console
   ```
2. **Create the connectors** in the Fly.io dashboard → your org → Sprites → Connectors.
   For each one, set access to **Sprite label `chit`**:
   - **GitHub**: Add connector → GitHub → approve OAuth with the `repo` scope.
   - **Telegram**: Custom API. Base URL `https://api.telegram.org`, auth method *URL path*,
     template `/bot{token}`, token from @BotFather, test URL `/getMe`.
   - **NVIDIA NIM**: Custom API. Base URL `https://integrate.api.nvidia.com`, auth method
     *header* (Bearer), token `nvapi-...` from build.nvidia.com, test URL
     `https://integrate.api.nvidia.com/v1/models`.
   - **Pinecone**: API key from [app.pinecone.io](https://app.pinecone.io) (free Starter
     plan). Chit creates the `chit` index (1024 dimensions, cosine, serverless aws us-east-1)
     on first use, or run `python3 -m chit.admin pinecone-ensure-index`.
   - **TypeSafeAI**: API key from [console.typesafe.ai](https://console.typesafe.ai).
     Check it with `python3 -m chit.admin jev-ping`.
   - **Apify**: API token from [console.apify.com](https://console.apify.com) → Settings →
     API & Integrations (free plan includes monthly credit). Check it with
     `python3 -m chit.admin apify-read https://fly.io/hacksgiving`.

   These three don't need `.env` entries: Chit reads their gateway URLs from
   `https://api.sprites.dev/v1/gateway/list`. Send `/status` after adding one.
3. **Fill in `.env`** from `.env.example`, copying each gateway URL from its connector's
   page. Set `ALLOWED_CHAT_IDS` to your Telegram chat ID, and set `TELEGRAM_WEBHOOK_SECRET`
   to a random string (`python3 -c "import secrets; print(secrets.token_urlsafe(24))"`).
4. **Deploy**:
   ```bash
   scripts/deploy.sh chit
   ```
   This copies the code, runs the tests, and creates the service:
   ```bash
   sprite-env services create chit --cmd python3 --args "-m,chit.server" \
     --dir /home/sprite/chit --env "PORT=8080,PYTHONUNBUFFERED=1" --http-port 8080
   ```
   It then runs `sprite config update --url-auth public` and calls `setWebhook` through the
   Telegram connector.
5. Message the bot `/status`.

The Sprite URL is public because Telegram can't log in to Fly. Chit rejects any webhook
call that doesn't carry the secret, and only answers chats listed in `ALLOWED_CHAT_IDS`.

## Models

The default chat model is `moonshotai/kimi-k3.1-pro` (`supports_tools: true`). Memory
embeddings come from Pinecone's hosted `multilingual-e5-large` (1024 dimensions). The owner can switch chat models from
Telegram with `/model` (tap a button, or `/model <id>`). The choice is saved on the Sprite
and shown in `/status`. Guests always use the default. The menu lists models verified
against this NIM key: Kimi K3.1 Pro, Nemotron 3 Ultra, Nemotron 3.5 Lightning, and
Poolside Laguna.

## Diff Mini App

Diff cards include a **View changes** button that launches a Telegram Mini App on the Sprite (`/app/diff?id=...`): file list, unified diff with line numbers, light/dark theme, and Approve / Discard via Telegram's MainButton. Guests still get a simulated PR. The page never includes secrets; access is limited to the chat that owns the diff, checked with Telegram `initData` HMAC.

## Stickers

Chit the Chick is a 10-sticker pack used sparingly: a greeting or first hello, a thanks, or a celebration (a PR opened or merged, tests passing, a job finished). There is no sticker on ordinary chat, errors, explanations, diffs or memory notes, and at most one every 10 messages or 15 minutes in a chat. The text reply is always sent too. Owner toggle: `/stickers on` or `/stickers off`. Add the moving pack: https://t.me/addstickers/chit_chick_moves_by_chit_your_bot (static version: https://t.me/addstickers/chit_chick_by_chit_your_bot)

## Run it locally

```bash
python3 -m unittest discover -s tests -t .        # no network needed
MOCK_LLM=1 python3 -m chit.simulate               # chat with a scripted fake model
MOCK_LLM=1 python3 -m chit.simulate "clone https://github.com/<you>/<repo>" "run <repo> python3 -m pytest -q"
```

To use real providers locally, set the provider URLs and keys directly
(`LLM_API_URL=https://integrate.api.nvidia.com/v1`, `LLM_API_KEY=...`). Keys are only used
when they're set, and `scripts/setup-sprite.sh` refuses to start on a Sprite if they are.

## 60-second demo script

The `demo/` folder holds a tiny project with one failing test, so the demo uses this same repo.

1. `/status`: "Running on a Sprite: yes ... Provider secrets in my environment: NONE."
2. "clone https://github.com/coderhema/chit, then run the tests in the demo folder"
   (`cd demo && python3 -m unittest -q`) -> "1 failed: test_add".
3. "fix it" -> Chit edits `demo/calc.py`, re-runs the test ("OK"), and sends the diff card.
4. Tap **Full diff**, then **Approve** -> "Opened PR #1: https://github.com/coderhema/chit/pull/1".
   Open the PR.
5. Wait for the Sprite to sleep, then ask "what do you remember about chit?" -> it recalls the
   failing test and the PR from project memory.

## License

MIT
