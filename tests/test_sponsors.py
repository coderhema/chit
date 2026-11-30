"""Jev diff check, Pinecone personal memory (/remember, /recall), Apify /read."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from chit.clients import Apify, Jev, Pinecone
from chit.jev_review import QUESTIONS, format_review, review_diff
from chit.memory import PineconeMemory, personal_project
from chit.reader import find_url, read_and_summarize, search_and_summarize, search_query
from .helpers import FakeTransport, make_origin_repo
from .test_agent_app import make_app

JEV_ANSWERS = {"answers": {
    "risk": {"type": "score", "score": 0.12, "confidence": 0.91},
    "matches_request": {"type": "noul", "noul": 0.97},
    "has_tests": {"type": "noul", "noul": 0.08},
    "leaks_secret": {"type": "noul", "noul": 0.01},
}}


class JevClientTest(unittest.TestCase):
    def test_posts_systemone_with_model_state_and_questions(self):
        fake = FakeTransport({("POST", "/v1/systemone"): JEV_ANSWERS})
        jev = Jev("https://api.sprites.dev/v1/gateway/typesafeai/abc", transport=fake)
        answers = jev.ask({"diff": "x"}, QUESTIONS)
        self.assertEqual(answers["risk"]["score"], 0.12)
        method, url, headers, body = fake.calls[0]
        self.assertTrue(url.endswith("/abc/v1/systemone"))
        self.assertNotIn("Authorization", headers)  # the gateway adds the key
        self.assertEqual(body["model"], "jev-latest")
        self.assertEqual(set(body["questions"]), {"risk", "matches_request", "has_tests",
                                                  "leaks_secret"})

    def test_base_with_v1_and_local_key(self):
        fake = FakeTransport({("POST", "/v1/systemone"): JEV_ANSWERS})
        jev = Jev("https://api.typesafe.ai/v1", api_key="k", transport=fake)
        jev.ask("s", {})
        _, url, headers, _ = fake.calls[0]
        self.assertEqual(url, "https://api.typesafe.ai/v1/systemone")
        self.assertEqual(headers["Authorization"], "Bearer k")

    def test_format_and_failure(self):
        text = format_review(JEV_ANSWERS["answers"])
        self.assertIn("Risk: low", text)
        self.assertIn("Matches the request: 97%", text)
        self.assertNotIn("Look closely", text)
        risky = dict(JEV_ANSWERS["answers"], risk={"score": 1.8, "confidence": 0.7})
        self.assertIn("Look closely", format_review(risky))

        class Broken:
            def ask(self, state, questions):
                raise RuntimeError("down")
        self.assertEqual(review_diff(Broken(), "t", "b", "s", "d"), "")
        self.assertEqual(review_diff(None, "t", "b", "s", "d"), "")


class JevOnDiffCardTest(unittest.TestCase):
    def test_card_includes_jev_check(self):
        tmp = Path(tempfile.mkdtemp())
        origin = make_origin_repo(tmp)
        app = make_app(tmp, ALLOWED_CHAT_IDS="1")
        fake = FakeTransport({("POST", "/v1/systemone"): JEV_ANSWERS})
        app.jev = Jev("https://gw/typesafeai/c", transport=fake)
        for i, text in enumerate([f"clone file://{origin}", "write demo NOTES.md hi",
                                  "propose demo Add notes"], 1):
            app.handle_update({"update_id": i, "message": {"chat": {"id": 1}, "text": text}})
        _, text, buttons = app.messenger.cards[0]
        self.assertIn("Jev check (TypeSafe AI)", text)
        review = next(c for c in fake.calls if isinstance(c[3]["state"], dict))
        self.assertIn("NOTES.md", review[3]["state"]["diff"])
        self.assertEqual([b[0] for b in buttons][:3], ["Approve", "Reject", "Full diff"])


class PersonalMemoryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.app = make_app(self.tmp, ALLOWED_CHAT_IDS="1")
        self.uid = 0

    def say(self, text, chat_id=1):
        self.uid += 1
        self.app.handle_update({"update_id": self.uid,
                                "message": {"chat": {"id": chat_id}, "text": text}})
        return self.app.messenger.sent[-1][1]

    def test_remember_then_recall_local(self):
        self.assertIn("Saved", self.say("/remember I deploy Chit on Fridays"))
        self.assertIn("I deploy Chit on Fridays", self.say("/recall when do I deploy"))
        self.assertIn("Send /remember", self.say("/remember"))

    def test_notes_are_per_chat(self):
        self.say("/remember owner secret plan")
        app = make_app(self.tmp, ALLOWED_CHAT_IDS="1,2")
        app.handle_update({"update_id": 99, "message": {"chat": {"id": 2}, "text": "/recall plan"}})
        self.assertIn("anything to remember yet", app.messenger.sent[-1][1])

    def test_pinecone_uses_chat_namespace(self):
        fake = FakeTransport({
            ("GET", "/indexes"): {"indexes": [{"name": "chit"}]},
            ("POST", "/embed"): {"data": [{"values": [0.3, 0.4]}]},
            ("POST", "/vectors/upsert"): {"upsertedCount": 1},
            ("POST", "/query"): {"matches": [{"score": 0.9, "metadata": {"note": "likes Go"}}]},
        })
        pc = Pinecone("https://gw/pinecone/c", "chit", "2025-04", transport=fake)
        self.app.agent.toolbox.memory = PineconeMemory(pc)
        self.assertIn("Pinecone", self.say("/remember likes Go"))
        self.assertIn("likes Go", self.say("/recall languages"))
        posts = [c for c in fake.calls if c[0] == "POST" and not c[1].endswith("/embed")]
        upsert = posts[0]
        self.assertTrue(upsert[1].endswith("/indexes/chit/vectors/upsert"))
        self.assertEqual(upsert[3]["namespace"], personal_project(1))
        self.assertEqual(posts[1][3]["namespace"], "chat-1")

    def test_pinecone_creates_missing_index_and_falls_back(self):
        from chit.memory import LocalMemory
        fake = FakeTransport({
            ("GET", "/indexes"): {"indexes": []},
            ("GET", "/indexes/chit"): {"status": {"ready": True}},
            ("POST", "/indexes"): {"name": "chit"},
        })
        pc = Pinecone("https://gw/pinecone/c", "chit", "2025-04", transport=fake)
        mem = PineconeMemory(pc)
        mem.ensure_index()
        create = [c for c in fake.calls if c[0] == "POST" and c[1].endswith("/indexes")][0]
        self.assertEqual(create[3]["dimension"], 1024)

        def broken(*a):
            raise RuntimeError("pinecone down")
        pc2 = Pinecone("https://gw/pinecone/c", "chit", "2025-04", transport=broken)
        mem2 = PineconeMemory(pc2, fallback=LocalMemory(self.tmp / "fb.json"))
        self.assertIn("local memory", mem2.remember("chat-1", "fallback note"))
        self.assertEqual(mem2.recall("chat-1", "fallback"), ["fallback note"])


class ApifyReadTest(unittest.TestCase):
    ITEMS = [{"metadata": {"url": "https://fly.io/hacksgiving", "title": "Hacksgiving"},
              "markdown": "# Hacksgiving\nBuild an agent on a Sprite."}]

    def fake(self):
        return FakeTransport({
            ("POST", "/runs"): {"data": {"id": "r1", "status": "READY"}},
            ("GET", "/actor-runs/r1"): {"data": {"id": "r1", "status": "SUCCEEDED",
                                                 "defaultDatasetId": "d1"}},
            ("GET", "/datasets/d1/items"): self.ITEMS,
        })

    def test_client_runs_rag_web_browser(self):
        fake = self.fake()
        page = Apify("https://gw/apify/c", transport=fake).fetch_page(
            "https://fly.io/hacksgiving", sleep=lambda s: None)
        self.assertEqual(page["title"], "Hacksgiving")
        _, url, headers, body = fake.calls[0]
        self.assertTrue(url.endswith("/v2/actors/apify~rag-web-browser/runs"))
        self.assertTrue(fake.calls[1][1].endswith("/v2/actor-runs/r1"))
        self.assertTrue(fake.calls[2][1].endswith("/v2/datasets/d1/items"))
        self.assertEqual(body["query"], "https://fly.io/hacksgiving")
        self.assertNotIn("Authorization", headers)

    def test_read_command(self):
        tmp = Path(tempfile.mkdtemp())
        app = make_app(tmp, ALLOWED_CHAT_IDS="1", GUEST_MODE="on")
        say = lambda t, c=1, u=[0]: (u.__setitem__(0, u[0] + 1), app.handle_update(
            {"update_id": u[0], "message": {"chat": {"id": c}, "text": t}}),
            app.messenger.sent[-1][1])[2]
        self.assertIn("Apify connector isn't set up", say("/read https://fly.io/hacksgiving"))
        app.apify = Apify("https://gw/apify/c", transport=self.fake())
        out = say("/read https://fly.io/hacksgiving")
        self.assertIn("Build an agent on a Sprite", out)
        guest = say("/read https://fly.io/hacksgiving", c=5)
        self.assertNotIn("owner-only", guest.lower())
        self.assertIn("Build an agent on a Sprite", guest)

    def test_summarize_with_llm(self):
        class LLM:
            def chat(self, messages, tools=None, max_tokens=None, model=None):
                self.seen = messages
                return {"content": "A hackathon page."}

        class FakeApify:
            def fetch_page(self, url):
                return {"url": url, "title": "T", "markdown": "body"}
        out = read_and_summarize(FakeApify(), LLM(), "https://x.dev")
        self.assertIn("A hackathon page.", out)
        self.assertIn("fetched with Apify", out)

        self.assertEqual(find_url("/read <https://x.dev/a>."), "https://x.dev/a")

    def test_search_runs_rag_web_browser_with_a_query(self):
        items = [
            {"metadata": {"url": "https://fly.io/sprites", "title": "Sprites"},
             "markdown": "A Sprite is a small Linux computer on Fly.io."},
            {"metadata": {"url": "https://docs.fly.io/sprites", "title": "Docs"},
             "markdown": "Sprites can sleep when idle."},
        ]
        fake = FakeTransport({
            ("POST", "/runs"): {"data": {"id": "r1", "status": "READY"}},
            ("GET", "/actor-runs/r1"): {"data": {"id": "r1", "status": "SUCCEEDED",
                                                 "defaultDatasetId": "d1"}},
            ("GET", "/datasets/d1/items"): items,
        })
        hits = Apify("https://gw/apify/c", transport=fake).search(
            "Fly.io Sprites", sleep=lambda s: None)
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0]["title"], "Sprites")
        self.assertEqual(fake.calls[0][3]["query"], "Fly.io Sprites")
        self.assertEqual(fake.calls[0][3]["maxResults"], 3)

    def test_search_command_is_owner_only(self):
        tmp = Path(tempfile.mkdtemp())
        app = make_app(tmp, ALLOWED_CHAT_IDS="1", GUEST_MODE="on")
        say = lambda t, c=1, u=[0]: (u.__setitem__(0, u[0] + 1), app.handle_update(
            {"update_id": u[0], "message": {"chat": {"id": c}, "text": t}}),
            app.messenger.sent[-1][1])[2]
        self.assertIn("Apify connector isn't set up", say("search the web for Fly.io Sprites"))
        app.apify = Apify("https://gw/apify/c", transport=self.fake())
        out = say("search the web for Fly.io Hacksgiving")
        self.assertIn("https://fly.io/hacksgiving", out)
        self.assertIn("Hacksgiving", out)
        guest = say("look up Fly.io Hacksgiving", c=5)
        self.assertNotIn("owner-only", guest.lower())
        self.assertIn("https://fly.io/hacksgiving", guest)
        self.assertEqual(search_query("search the web for Fly.io Sprites"), "Fly.io Sprites")
        self.assertEqual(search_query("/search NVIDIA NIM"), "NVIDIA NIM")

    def test_search_and_summarize_lists_sources(self):
        class LLM:
            def chat(self, messages, tools=None, max_tokens=None, model=None):
                return {"content": "Short answer."}

        class FakeApify:
            def search(self, query):
                self.query = query
                return [{"url": "https://a.example", "title": "A", "markdown": "aaa"},
                        {"url": "https://b.example", "title": "B", "markdown": "bbb"}]
        out = search_and_summarize(FakeApify(), LLM(), "look up example topic")
        self.assertIn("Short answer.", out)
        self.assertIn("https://a.example", out)
        self.assertIn("https://b.example", out)
        self.assertIn("fetched with Apify", out)



if __name__ == "__main__":
    unittest.main()


class DiscoveryTest(unittest.TestCase):
    def test_status_picks_up_new_connectors(self):
        from unittest.mock import patch
        tmp = Path(tempfile.mkdtemp())
        app = make_app(tmp, ALLOWED_CHAT_IDS="1")
        app.cfg = __import__("dataclasses").replace(app.cfg, mock_llm=False)
        found = {"typesafe": "https://api.sprites.dev/v1/gateway/typesafe/t1",
                 "apify": "https://api.sprites.dev/v1/gateway/apify/a1"}
        with patch("chit.sprite.discover_connectors", return_value=found) as disc:
            app.handle_update({"update_id": 1, "message": {"chat": {"id": 1}, "text": "/status"}})
        disc.assert_called_once()
        self.assertIsNotNone(app.jev)
        self.assertEqual(app.jev.base_url, found["typesafe"])
        self.assertEqual(app.apify.base_url, found["apify"])
        text = app.messenger.sent[-1][1]
        self.assertIn("Jev diff check (TypeSafe AI): on", text)
        self.assertIn("Page reader (Apify): on", text)
