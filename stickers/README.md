# Chit the Chick sticker pack

Same yellow chick as Chit's Telegram profile photo: soft 3D toy look, navy eyes, orange beak.

| Moment | File | Emoji |
|---|---|---|
| hi / wave | `hi` | 👋 |
| thumbs-up / ok | `ok` | 👍 |
| thinking | `think` | 🤔 |
| working / typing | `work` | 💻 |
| celebrating | `yay` | 🎉 |
| oops / tests fail | `oops` | 😅 |
| approve please | `approve` | ✅ |
| sleepy / later | `sleepy` | 😴 |
| heart / thanks | `heart` | ❤️ |
| confused / huh | `huh` | 😕 |

Moving pack: https://t.me/addstickers/chit_chick_moves_by_chit_your_bot
Static pack: https://t.me/addstickers/chit_chick_by_chit_your_bot

`png/` is the transparent 512×512 source with a thin white outline. `webp/` is the static sticker (under 512 KB). `webm/` is the looping VP9 video sticker (≤3s, 24 fps, ≤256 KB, alpha, no audio). `pack.json` stores the set name and sticker `file_id`s (video first, static fallback; not secrets). `raw/` is the generated art before background removal. Rebuild stills with `process_stickers.py` and motion with `animate_stickers.py` (Pillow + numpy + ffmpeg).
