import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from pocketdev.agent import Agent, MockLLM
from pocketdev.app import App, ConsoleMessenger
from pocketdev.clients import LLM, Pinecone, Telegram, chunk_text
from pocketdev.config import Config
from pocketdev.memory import LocalMemory, PineconeMemory
from pocketdev.server import make_handler
from pocketdev.tools import Toolbox
from pocketdev.workspace import Workspace

from .helpers import FakeTransport, make_origin_repo


class ScriptedLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, tools=None):
        self.seen.append(messages)
        return self.replies.pop(0)


def tool_call(name, **args):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def make_app(tmp: Path, **overrides) -> App:
    env = {"MOCK_LLM": "1", "WORKSPACE_DIR": str(tmp / "ws"), "DATA_DIR": str(tmp / "data"),
           "ALLOW_FILE_URLS": "1", "TELEGRAM_WEBHOOK_SECRET": "s3cret", **overrides}
    return App.from_config(Config.from_env(env), ConsoleMessenger())


class AgentTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.ws = Workspace(self.tmp / "ws", allow_file_urls=True)
        self.box = Toolbox(self.ws, LocalMemory(self.tmp / "m.json"), None)

    def test_tool_loop_then_answer(self):
        origin = make_origin_repo(self.tmp)
        llm = ScriptedLLM([tool_call("clone_repo", url=f"file://{origin}"),
                           tool_call("run_command", repo="demo", command="python3 -m unittest -q"),
                           {"role": "assistant", "content": "Tests pass."}])
        reply = Agent(llm, self.box).handle(1, "clone and test")
        self.assertEqual(reply, "Tests pass.")
        tool_msgs = [m for m in llm.seen[-1] if m["role"] == "tool"]
        self.assertIn("Cloned demo", tool_msgs[0]["content"])
        self.assertIn("exit code: 0", tool_msgs[1]["content"])

    def test_bad_tool_args_reported_to_model(self):
        llm = ScriptedLLM([tool_call("read_file", repo="nope", path="x"),
                           {"role": "assistant", "content": "ok"}])
        Agent(llm, self.box).handle(1, "read")
        self.assertIn("Error", llm.seen[-1][-1]["content"])

    def test_github_tools_hidden_without_connector(self):
        names = {s["function"]["name"] for s in self.box.specs()}
        self.assertNotIn("open_pull_request", names)
        self.assertEqual(self.box.call("create_issue", {"repo_slug": "a/b", "title": "t", "body": "b"}),
                         "Unknown or unavailable tool: create_issue")

    def test_step_limit(self):
        llm = ScriptedLLM([tool_call("list_repos")] * 3)
        reply = Agent(llm, self.box, max_steps=3).handle(1, "loop")
        self.assertIn("step limit", reply)

    def test_mock_llm_round_trip(self):
        reply = Agent(MockLLM(), self.box).handle(1, "remember demo: flaky test in test_io")
        self.assertIn("Saved", reply)
        self.assertIn("flaky", Agent(MockLLM(), self.box).handle(2, "recall demo flaky"))


class MemoryTest(unittest.TestCase):
    def test_local_memory_ranks_by_overlap(self):
        mem = LocalMemory(Path(tempfile.mkdtemp()) / "m.json")
        mem.remember("Repo A", "uses poetry for deps")
        mem.remember("Repo A", "flaky network test in test_http")
        self.assertEqual(mem.recall("repo-a", "which test is flaky")[0],
                         "flaky network test in test_http")
        self.assertEqual(mem.recall("other", "x"), [])

    def test_pinecone_memory_paths(self):
        fake = FakeTransport({
            ("POST", "/embeddings"): {"data": [{"embedding": [0.1, 0.2]}]},
            ("POST", "/indexes/pocket-dev/query"): {"matches": [{"metadata": {"note": "hi"}}]},
        })
        llm = LLM("https://gw/nim/c1/v1", "m", "e", transport=fake)
        pc = Pinecone("https://gw/pinecone/c2", "pocket-dev", "2025-04", transport=fake)
        mem = PineconeMemory(pc, llm)
        mem.remember("coderhema/demo", "note")
        self.assertEqual(mem.recall("coderhema/demo", "q"), ["hi"])
        upsert = next(c for c in fake.calls if c[1].endswith("/vectors/upsert"))
        self.assertEqual(upsert[1], "https://gw/pinecone/c2/indexes/pocket-dev/vectors/upsert")
        self.assertEqual(upsert[3]["namespace"], "coderhema-demo")
        self.assertNotIn("Api-Key", upsert[2])
        embed = fake.calls[0]
        self.assertEqual(embed[3]["input_type"], "passage")


class ClientTest(unittest.TestCase):
    def test_chunking(self):
        parts = chunk_text("a\n" * 5000, limit=4000)
        self.assertTrue(all(len(p) <= 4000 for p in parts))
        self.assertEqual("".join(parts).count("a"), 5000)

    def test_telegram_gateway_url_has_no_token(self):
        fake = FakeTransport()
        Telegram("https://api.sprites.dev/v1/gateway/custom/conn_tg", transport=fake).send_message(5, "hi")
        method, url, headers, body = fake.calls[0]
        self.assertEqual(url, "https://api.sprites.dev/v1/gateway/custom/conn_tg/sendMessage")
        self.assertEqual(body["chat_id"], 5)

    def test_llm_key_only_when_set(self):
        fake = FakeTransport({("POST", "/chat/completions"):
                              {"choices": [{"message": {"role": "assistant", "content": "x"}}]}})
        LLM("https://gw", "m", "e", transport=fake).chat([])
        LLM("https://integrate.api.nvidia.com/v1", "m", "e", "nvapi-x", transport=fake).chat([])
        self.assertNotIn("Authorization", fake.calls[0][2])
        self.assertEqual(fake.calls[1][2]["Authorization"], "Bearer nvapi-x")


class AppTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_commands_and_auth(self):
        app = make_app(self.tmp, ALLOWED_CHAT_IDS="42")
        app.handle_update({"update_id": 1, "message": {"chat": {"id": 42}, "text": "/status"}})
        app.handle_update({"update_id": 1, "message": {"chat": {"id": 42}, "text": "/status"}})
        app.handle_update({"update_id": 2, "message": {"chat": {"id": 7}, "text": "run x ls"}})
        sent = app.messenger.sent
        self.assertEqual(len(sent), 2)  # duplicate update ignored
        self.assertIn("Provider secrets in my environment: NONE", sent[0][1])
        self.assertIn("Not authorized", sent[1][1])

    def test_webhook_server(self):
        app = make_app(self.tmp)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            health = json.loads(urllib.request.urlopen(f"{base}/health").read())
            self.assertTrue(health["ok"])
            update = json.dumps({"update_id": 9, "message": {"chat": {"id": 1}, "text": "/help"}}).encode()
            bad = urllib.request.Request(f"{base}/telegram", data=update, method="POST",
                                         headers={"X-Telegram-Bot-Api-Secret-Token": "wrong"})
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(bad)
            self.assertEqual(ctx.exception.code, 401)
            good = urllib.request.Request(f"{base}/telegram", data=update, method="POST",
                                          headers={"X-Telegram-Bot-Api-Secret-Token": "s3cret"})
            self.assertEqual(urllib.request.urlopen(good).status, 200)
            for _ in range(50):
                if app.messenger.sent:
                    break
                threading.Event().wait(0.05)
            self.assertIn("Pocket Dev", app.messenger.sent[0][1])
        finally:
            server.shutdown()


if __name__ == "__main__":
    unittest.main()
