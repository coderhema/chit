# Chit

## What Chit is

Chit is a coding bot.
You talk to Chit in Telegram, on your phone.
Chit lives on a Fly.io Sprite.
A Sprite is a small Linux computer in the cloud.
The Sprite can sleep when you do not use it.
A new message wakes it.

You tell Chit what to do in plain words.
You do not need special commands for most work.

## What it can do

Chit can chat with you.
It uses short, plain sentences.

Chit can save notes about you and about a project.
You can say "remember that my exam is Friday at 9."
Chit stores the note.
You can later say "when is my exam?"
Chit looks up the note and answers you.

Chit can read a web page when you send a link.
This is for the owner only.
Chit can also search the web.
You can say "search the web for Fly.io Sprites" or "look up Fly.io Sprites."
Chit gives a short summary and source links.
Web search is for the owner only.

Chit can fix code.
You can say "fix the failing test in demo."
Chit clones the repo on the Sprite.
It reads the files.
It runs the tests.
It changes the code.
Then it sends you a change card (the diff card).
The card shows what changed.

TypeSafe AI Jev checks the change.
Jev looks for risk.
Jev also checks that the change matches your request.
Jev checks that the change does not expose a secret.
The card shows this check.
If Jev is down, Chit still sends the card.

The card has buttons.
Tap **View changes** to see the full change on your phone.
Tap **Approve** to push the change.
For the owner, Approve opens a real GitHub pull request.
Tap **Reject** to throw the change away.
Chit does not publish a change until you tap Approve.

If you send a new chat message while Chit is still writing, Chit answers the latest message.
A coding job keeps running.
An approval or a change card also keeps running.

Guests can try the `demo/` folder in this repo.
A guest sees a practice pull request.
Chit does not push a guest change.
Guests can chat, run the demo, and search the web.
Each guest can send up to 100 chat messages a day.
Each guest can run up to 20 demo coding jobs a day.
Each guest can run up to 20 web searches a day.
A guest cannot push a change to the real repo.

## Built with

Chit uses these tools:

- **Fly.io Sprites** — this is the computer that runs Chit.
- **Telegram** — this is how you talk to Chit.
- **GitHub** — this is how Chit opens a pull request.
- **NVIDIA NIM** — this is the model that chats and edits code.
- **Pinecone** — this is how Chit finds saved notes by meaning.
- **TypeSafe AI Jev** — this is how Chit checks a code change.
- **Apify** — this is how Chit reads a page and searches the web.

Chit is only Python 3.
You do not install extra Python packages on the Sprite.

## How to try it

Open this link in Telegram: [t.me/chit_your_bot](https://t.me/chit_your_bot).

Send a message to the bot.

If you are the owner, you get full access.
If you are a guest, you can try the demo.

To see a simple demo:

1. Send `/status`.
2. Send "fix the failing test in demo."
3. Wait for the change card.
4. Tap **View changes**.
5. Tap **Approve** if you want to keep the change. A guest sees a practice result. Chit does not push a guest change.

## How to run it

You can run the tests on your own computer. You do not need a network.

```bash
python3 -m unittest discover -s tests -t .
```

You can also try a fake chat on your own computer:

```bash
MOCK_LLM=1 python3 -m chit.simulate
```

To run the real bot, do these steps.

1. Create a Sprite.

```bash
sprite create chit --label chit --skip-console
```

2. Add the services in the Fly.io dashboard. Open your org, then Sprites, then Connectors. Give each service access to the Sprite label `chit`.

   - Add **GitHub**. Approve access to your repos.
   - Add **Telegram** as a custom API. Use base URL `https://api.telegram.org`. Use URL-path auth with the template `/bot{token}`. Use the token from @BotFather.
   - Add **NVIDIA NIM** as a custom API. Use base URL `https://integrate.api.nvidia.com`. Use a Bearer header and your NIM key.
   - Add **Pinecone** with your Pinecone key.
   - Add **TypeSafeAI** with your TypeSafe AI key.
   - Add **Apify** with your Apify token.

3. Copy `.env.example` to `.env`. Set `ALLOWED_CHAT_IDS` to your Telegram chat id. Set `TELEGRAM_WEBHOOK_SECRET` to a long random string. Copy each service URL from the connector page into `.env`.

4. Deploy the bot.

```bash
scripts/deploy.sh chit
```

This copy puts the code on the Sprite.
It runs the tests.
It starts the Chit service.
It tells Telegram where to send messages.

5. Send `/status` to the bot.
The reply must show that the Sprite is running.
The reply must show that no provider keys are in the bot environment.

To use real services on your own computer, set the service URLs and keys in your environment.
Do not put those keys into the Sprite `.env`.
The setup script will refuse to start if those keys are present on the Sprite.

## Safety

Chit does not store provider keys in the code.
The keys also do not live in the Sprite environment.

Fly.io Sprite connectors hold the keys.
Chit calls each service through the Sprite gateway.
If a connector is missing, that feature turns off.
The rest of Chit still works.

The public Sprite URL receives Telegram messages.
Chit rejects a message that does not carry the webhook secret.
Chit answers only the chats in `ALLOWED_CHAT_IDS`, plus guests when guest mode is on.

The change view is only for the chat that owns the change.
Chit does not put keys on that page.

## License

MIT
