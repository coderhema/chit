"""Co-author trailer on real GitHub-API commits and on guest simulated PRs."""
import subprocess
import tempfile
import unittest
from pathlib import Path

from chit.clients import GitHub
from chit.coauthor import DEFAULT_EMAIL, DEFAULT_NAME, PR_FOOTER, commit_message, pr_body, trailer
from chit.config import Config
from chit.memory import LocalMemory
from chit.tools import Toolbox
from chit.workspace import Workspace

from .helpers import FakeTransport, make_origin_repo


class TrailerTest(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(trailer(), f"Co-authored-by: {DEFAULT_NAME} <{DEFAULT_EMAIL}>")
        self.assertEqual(DEFAULT_EMAIL, "chit-your-bot@users.noreply.github.com")
        self.assertEqual(DEFAULT_NAME, "Chit")

    def test_commit_message_appends_once(self):
        msg = commit_message("Fix add")
        self.assertTrue(msg.startswith("Fix add\n\nCo-authored-by: Chit <"))
        self.assertIn(f"<{DEFAULT_EMAIL}>", msg)
        again = commit_message(msg)
        self.assertEqual(again.count("Co-authored-by:"), 1)

    def test_custom_name_and_email(self):
        self.assertEqual(trailer("Chit Bot", "bot@example.com"),
                         "Co-authored-by: Chit Bot <bot@example.com>")

    def test_pr_body_footer(self):
        self.assertTrue(pr_body("fix the typo").endswith(PR_FOOTER + "\n"))
        self.assertEqual(pr_body(PR_FOOTER).count(PR_FOOTER), 1)

    def test_config_defaults_and_env(self):
        cfg = Config.from_env({})
        self.assertEqual(cfg.coauthor_name, "Chit")
        self.assertEqual(cfg.coauthor_email, DEFAULT_EMAIL)
        cfg = Config.from_env({"CHIT_COAUTHOR_NAME": "Chit Bot",
                               "CHIT_COAUTHOR_EMAIL": "111+chit[bot]@users.noreply.github.com"})
        self.assertEqual(cfg.coauthor_name, "Chit Bot")
        self.assertEqual(cfg.coauthor_email, "111+chit[bot]@users.noreply.github.com")
        # blank env falls back to the default, not an empty trailer
        cfg = Config.from_env({"CHIT_COAUTHOR_NAME": "  ", "CHIT_COAUTHOR_EMAIL": ""})
        self.assertEqual(cfg.coauthor_name, "Chit")
        self.assertEqual(cfg.coauthor_email, DEFAULT_EMAIL)


class RealPrCoauthorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.origin = make_origin_repo(self.tmp)
        self.ws = Workspace(self.tmp / "ws", allow_file_urls=True, command_timeout=30)
        self.ws.clone(f"file://{self.origin}")
        subprocess.run(["git", "-C", str(self.ws.repo_dir("demo")), "remote", "set-url", "origin",
                        "https://github.com/coderhema/demo.git"], check=True)
        self.ws.write_file("demo", "calc.py", "def add(a, b):\n    return a + b  # fixed\n")

    def _gh(self):
        fake = FakeTransport({
            ("GET", "/git/ref/heads/main"): {"object": {"sha": "parent"}},
            ("GET", "/git/commits/parent"): {"tree": {"sha": "basetree"}},
            ("POST", "/git/blobs"): {"sha": "blob"},
            ("POST", "/git/trees"): {"sha": "tree"},
            ("POST", "/git/commits"): {"sha": "commit"},
            ("POST", "/git/refs"): {},
            ("POST", "/pulls"): {"number": 7, "html_url": "https://github.com/coderhema/demo/pull/7"},
        })
        return GitHub("https://gw/github/conn", transport=fake), fake

    def test_git_data_api_commit_and_pr_body_get_credit(self):
        gh, fake = self._gh()
        result = self.ws.open_pull_request(gh, "demo", "chit/fix", "Fix add", "the body")
        self.assertIn("PR #7", result)
        commit = next(b for m, u, h, b in fake.calls if u.endswith("/git/commits"))
        self.assertEqual(commit["message"], commit_message("Fix add"))
        self.assertIn("Co-authored-by: Chit <chit-your-bot@users.noreply.github.com>", commit["message"])
        pull = next(b for m, u, h, b in fake.calls if u.endswith("/pulls"))
        self.assertEqual(pull["title"], "Fix add")
        self.assertIn("the body", pull["body"])
        self.assertIn(PR_FOOTER, pull["body"])

    def test_custom_coauthor_on_workspace(self):
        self.ws.coauthor_name = "Chit Bot"
        self.ws.coauthor_email = "99+chit[bot]@users.noreply.github.com"
        gh, fake = self._gh()
        self.ws.open_pull_request(gh, "demo", "chit/fix", "Fix add", "body")
        commit = next(b for m, u, h, b in fake.calls if u.endswith("/git/commits"))
        self.assertIn("Co-authored-by: Chit Bot <99+chit[bot]@users.noreply.github.com>",
                      commit["message"])


    def test_github_login_is_resolved_to_noreply(self):
        self.ws.coauthor_github = "chit-helper"
        gh, fake = self._gh()
        fake.routes[("GET", "/users/chit-helper")] = {"id": 42, "login": "chit-helper",
                                                       "name": None}
        self.ws.open_pull_request(gh, "demo", "chit/fix", "Fix add", "body")
        commit = next(b for m, u, h, b in fake.calls if u.endswith("/git/commits"))
        self.assertIn("Co-authored-by: chit-helper <42+chit-helper@users.noreply.github.com>",
                      commit["message"])


class SimulatedPrCoauthorTest(unittest.TestCase):
    def test_guest_simulated_pr_includes_trailer_and_footer(self):
        tmp = Path(tempfile.mkdtemp())
        origin = make_origin_repo(tmp)
        ws = Workspace(tmp / "ws", allow_file_urls=True)
        fake = FakeTransport({
            ("POST", "/pulls"): {"number": 9, "html_url": "https://example/pull/9"},
        })
        box = Toolbox(ws, LocalMemory(tmp / "m.json"),
                      github=GitHub("https://gw/github/c", transport=fake), chat_id=99)
        box.call("clone_repo", {"url": f"file://{origin}"})
        box.call("write_file", {"repo": "demo", "path": "calc.py",
                                "content": "def add(a, b):\n    return a + b  # simulated\n"})
        box.call("propose_changes", {"repo": "demo", "title": "Fix add", "body": "fix"})
        proposal = next(iter(box.proposals.values()))
        proposal.simulate = True
        result = box.approve(proposal.id)
        self.assertIn("Simulated PR", result)
        self.assertIn("return a + b", result)
        self.assertIn("fix", result)
        self.assertIn(PR_FOOTER, result)
        self.assertIn("Commit message:", result)
        self.assertIn("Co-authored-by: Chit <chit-your-bot@users.noreply.github.com>", result)
        self.assertEqual(fake.calls, [])


class GitHubCoauthorTest(unittest.TestCase):
    def test_noreply_format(self):
        from chit.coauthor import noreply_email
        self.assertEqual(noreply_email(123, "chit-bot[bot]"),
                         "123+chit-bot[bot]@users.noreply.github.com")

    def test_resolve_login(self):
        from chit.coauthor import resolve_github_coauthor
        from chit.clients import GitHub
        from .helpers import FakeTransport
        fake = FakeTransport({("GET", "/users/chit-helper"): {"id": 42, "login": "chit-helper",
                                                              "name": "Chit"}})
        gh = GitHub("https://gw/github/c", transport=fake)
        self.assertEqual(resolve_github_coauthor(gh, "@chit-helper"),
                         ("Chit", "42+chit-helper@users.noreply.github.com"))

    def test_default_is_not_the_stranger(self):
        self.assertNotEqual(DEFAULT_EMAIL, "chit@users.noreply.github.com")


if __name__ == "__main__":
    unittest.main()
