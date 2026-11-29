"""Markdown → Telegram HTML converter, chunking, and send fallback."""
from __future__ import annotations

import unittest

from chit.clients import Telegram
from chit.http import HttpError
from chit.telegram_html import chunk_html, strip_markdown, to_html

from .helpers import FakeTransport

# The medes-et-bayse repo summary Chit sent as raw markdown on Telegram.
MEDES_SAMPLE = """\
I've successfully cloned your repository `coderhema/medes-et-bayse`. Here's what I found:

## Repository Overview
**medes-et-bayse** - An autonomous trading agent for Bayse Markets (a prediction market platform in Africa).

### Key Components:
- **Architecture**: Trading agent loop that scans events, filters, predicts using SLM, researches, sizes positions via fractional Kelly, manages risk, and executes orders
- **Prediction SLM**: `potion-base-8M` model - a ~30MB static embedding model that runs on CPU with no torch dependency
- **Telegram Bot**: Integrated with commands like `/agent`, `/quote`, `/order`, `/balance`, `/portfolio`
- **Data**: Uses `data/resolved_markets.json.gz` with 6,556 resolved binary markets

### Test Results (from README):
- **SLM performance**: About as accurate as market price baseline
- **24h horizon**: 73.7% hit rate with text-free head
- **7d horizon**: 83.8% hit rate
- **Fee-aware backtest**: Positive ROI at 0.08 threshold but CIs include zero (not statistically significant)

### Notable Features:
- DRY_RUN=true by default (logs what would buy, sends no orders)
- Fee-aware edge filtering (≥ 0.08 default)
- Fractional Kelly sizing with ≤5%/trade risk limit
- One position per market rule
- Multi-market event renormalization

The project appears well-structured with clear separation of concerns between strategy, risk management, prediction, and execution layers. Would you like me to run the tests or explore any specific part of the codebase?
"""


class ConvertTest(unittest.TestCase):
    def test_escapes_amp_lt_gt(self):
        self.assertEqual(to_html("a < b & c > d"), "a &lt; b &amp; c &gt; d")

    def test_headings_bold_with_blank_line(self):
        html = to_html("intro\n## Overview")
        self.assertEqual(html, "intro\n\n<b>Overview</b>")
        # Already-blank line is not doubled; no emoji added.
        html = to_html("intro\n\n### Next")
        self.assertEqual(html, "intro\n\n<b>Next</b>")
        self.assertNotIn("&#", html)
        self.assertNotRegex(html, r"[🔖📌📍✨]")

    def test_bold_italic_strike(self):
        self.assertEqual(to_html("**bold**"), "<b>bold</b>")
        self.assertEqual(to_html("*italic*"), "<i>italic</i>")
        self.assertEqual(to_html("_italic_"), "<i>italic</i>")
        self.assertEqual(to_html("~~gone~~"), "<s>gone</s>")
        self.assertIn("<b><i>both</i></b>", to_html("***both***"))
        # Underscores in identifiers stay literal.
        self.assertEqual(to_html("foo_bar_baz"), "foo_bar_baz")

    def test_inline_and_fenced_code(self):
        self.assertEqual(to_html("`x < y`"), "<code>x &lt; y</code>")
        html = to_html("```python\nprint('<hi>')\n```")
        self.assertEqual(
            html,
            '<pre><code class="language-python">print(\'&lt;hi&gt;\')</code></pre>',
        )
        html = to_html("```\nplain\n```")
        self.assertEqual(html, "<pre><code>plain</code></pre>")

    def test_links(self):
        self.assertEqual(
            to_html("[docs](https://example.com/?a=1&b=2)"),
            '<a href="https://example.com/?a=1&amp;b=2">docs</a>',
        )

    def test_lists_and_quotes_and_rules(self):
        html = to_html("- one\n* two\n  - nest\n1. first\n2. second")
        self.assertIn("• one", html)
        self.assertIn("• two", html)
        self.assertIn("  • nest", html)
        self.assertIn("1. first", html)
        self.assertIn("2. second", html)
        self.assertNotIn("- one", html)
        self.assertEqual(to_html("> said\n> so"), "<blockquote>said\nso</blockquote>")
        self.assertEqual(to_html("keep\n---\nthis"), "keep\nthis")

    def test_tables_become_bullets_or_pre(self):
        compact = to_html("| Feature | Value |\n| --- | --- |\n| Hit rate | 83.8% |")
        self.assertIn("•", compact)
        self.assertIn("Hit rate", compact)
        self.assertIn("83.8%", compact)
        self.assertNotIn("<table", compact)
        wide = to_html("| A | B | C |\n| --- | --- | --- |\n| 1 | 2 | 3 |")
        self.assertTrue(wide.startswith("<pre>"))
        self.assertTrue(wide.endswith("</pre>"))
        self.assertIn("A", wide)
        self.assertIn("1", wide)

    def test_medes_et_bayse_repo_summary(self):
        html = to_html(MEDES_SAMPLE)
        # No raw markdown left.
        self.assertNotIn("## ", html)
        self.assertNotIn("### ", html)
        self.assertNotIn("**", html)
        self.assertNotRegex(html, r"(?m)^- ")
        # Headings became bold lines with a blank line before (not at the start).
        self.assertIn("\n\n<b>Repository Overview</b>\n", html)
        self.assertIn("<b>Key Components:</b>", html)
        self.assertIn("<b>Test Results (from README):</b>", html)
        self.assertIn("<b>Notable Features:</b>", html)
        # Bold labels, inline code, bullets, key numbers.
        self.assertIn("<b>medes-et-bayse</b>", html)
        self.assertIn("<code>coderhema/medes-et-bayse</code>", html)
        self.assertIn("<code>potion-base-8M</code>", html)
        self.assertIn("<code>data/resolved_markets.json.gz</code>", html)
        self.assertIn("• <b>Architecture</b>:", html)
        self.assertIn("• <b>Prediction SLM</b>:", html)
        self.assertIn("• <b>24h horizon</b>: 73.7% hit rate", html)
        self.assertIn("• <b>7d horizon</b>: 83.8% hit rate", html)
        self.assertIn("/agent", html)
        self.assertIn("≥ 0.08", html)
        # Escaping did not mangle existing unicode.
        self.assertNotIn("&amp;gt;", html)
        self.assertIn("<code>/agent</code>", html)

    def test_strip_markdown_plain_fallback(self):
        plain = strip_markdown(MEDES_SAMPLE)
        self.assertNotIn("## ", plain)
        self.assertNotIn("**", plain)
        self.assertIn("Repository Overview", plain)
        self.assertIn("• Architecture", plain)
        self.assertIn("potion-base-8M", plain)
        self.assertNotIn("<b>", plain)


class ChunkTest(unittest.TestCase):
    def test_does_not_break_tags_or_entities(self):
        html = "<b>" + "alpha " * 40 + "a &amp; b</b>"
        parts = chunk_html(html, limit=50)
        self.assertGreater(len(parts), 1)
        for part in parts:
            self.assertLessEqual(len(part), 50)
            self.assertTrue(part.startswith("<b>"), part)
            self.assertTrue(part.endswith("</b>"), part)
            self.assertNotIn("&amp", part.replace("&amp;", ""))  # no split entity
            self.assertNotIn("<b", part[3:-4])  # no half-tag in the body... loose check
        # Reconstruction of text nodes equals original inner text.
        inner = "".join(p[3:-4] for p in parts)
        self.assertEqual(inner.replace("\n", " ").split(), html[3:-4].split())

    def test_reopens_pre_code_across_chunks(self):
        body = "print(1)\n" * 40
        html = f'<pre><code class="language-python">{body}</code></pre>'
        parts = chunk_html(html, limit=90)
        self.assertGreater(len(parts), 1)
        for part in parts:
            self.assertLessEqual(len(part), 90)
            self.assertIn('<pre><code class="language-python">', part)
            self.assertTrue(part.endswith("</code></pre>"))
        # No tag split
        joined_inner = "".join(
            p.replace('<pre><code class="language-python">', "").replace("</code></pre>", "")
            for p in parts
        )
        self.assertIn("print(1)", joined_inner)


class SendFallbackTest(unittest.TestCase):
    def test_send_message_uses_html_parse_mode(self):
        fake = FakeTransport()
        Telegram("https://gw/tg", transport=fake).send_message(5, "hi **there**")
        method, url, headers, body = fake.calls[0]
        self.assertEqual(body["chat_id"], 5)
        self.assertEqual(body["parse_mode"], "HTML")
        self.assertEqual(body["text"], "hi <b>there</b>")

    def test_send_card_formats_and_keeps_buttons(self):
        fake = FakeTransport()
        Telegram("https://gw/tg", transport=fake).send_card(
            5, "## Review\n**2 files**", [("Approve", "ok")])
        body = fake.calls[0][3]
        self.assertEqual(body["parse_mode"], "HTML")
        self.assertIn("<b>Review</b>", body["text"])
        self.assertIn("<b>2 files</b>", body["text"])
        self.assertIn("inline_keyboard", body["reply_markup"])

    def test_falls_back_to_plain_when_html_rejected(self):
        sent = []

        def transport(method, url, headers, body, timeout):
            sent.append(dict(body))
            if body.get("parse_mode") == "HTML":
                raise HttpError(400, url, "Bad Request: can't parse entities: unsupported start tag")
            return {"ok": True}

        Telegram("https://gw/tg", transport=transport).send_message(5, "## Title\n**bold**")
        self.assertEqual(len(sent), 2)
        self.assertEqual(sent[0]["parse_mode"], "HTML")
        self.assertNotIn("parse_mode", sent[1])
        self.assertNotIn("**", sent[1]["text"])
        self.assertNotIn("## ", sent[1]["text"])
        self.assertIn("Title", sent[1]["text"])
        self.assertIn("bold", sent[1]["text"])

    def test_non_parse_errors_are_raised(self):
        def transport(method, url, headers, body, timeout):
            raise HttpError(403, url, "forbidden")

        with self.assertRaises(HttpError) as ctx:
            Telegram("https://gw/tg", transport=transport).send_message(5, "hi")
        self.assertEqual(ctx.exception.status, 403)


if __name__ == "__main__":
    unittest.main()
