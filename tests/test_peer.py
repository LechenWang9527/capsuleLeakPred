"""Check topic selection without launching a model."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import peer


class PeerTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = self.enterContext(tempfile.TemporaryDirectory(dir=peer.ROOT))
        self.enterContext(patch.object(peer, "INDEX", Path(folder)))
        self.invoke = self.enterContext(patch.object(peer, "invoke"))
        self.invoke.side_effect = lambda p, t, sid, w, o, rules: {
            "id": sid or str(self.invoke.call_count)
        }

    def test_isolation(self) -> None:
        for provider, topic, write in [
            ("agy", "a", False), ("codex", "a", False), ("agy", "b", False),
            ("agy", "a", True), ("agy", "a", False), ("agy", "a", True),
        ]:
            peer.manage(provider, topic, "send", "check", write)
        self.assertEqual([c.args[2] for c in self.invoke.call_args_list],
                         ["", "", "", "", "1", "4"])

    def test_lifecycle(self) -> None:
        for action in ("send", "once", "send", "new", "send", "archive", "send"):
            peer.manage("codex", "a", action, "check", False)
        self.assertEqual([c.args[2] for c in self.invoke.call_args_list],
                         ["", "", "1", "", "4", ""])

    def test_failed_replacement(self) -> None:
        peer.manage("agy", "a", "send", "check", False)
        with patch.object(peer, "invoke", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                peer.manage("agy", "a", "new", "check", False)
        self.assertEqual(peer.manage("agy", "a", "send", "check", False)["id"], "1")


class ResearchTests(unittest.TestCase):
    """Verify exact per-turn permissions without network calls."""

    @patch.object(peer.subprocess, "check_output", return_value=b"<b>Test page</b>\n200")
    def test_routes(self, run) -> None:
        note, rules = peer.research_access("工业检测", "sensor 1.2", ["https://arxiv.org/abs/1"])
        self.assertIn("--preset web_fast", note)
        self.assertIn("--channels arxiv,openalex", note)
        self.assertIn("sensor 1[.]2", rules[1])
        self.assertEqual(len(rules), 2)
        self.assertIn("Test page", note)
        run.return_value = b"moved\n302"
        with self.assertRaises(ValueError):
            peer.page_excerpt("https://arxiv.org/abs/1")
        self.assertIn("--config configs/peer_web.json", note)
        self.assertEqual(peer.research_access("", "", []), ("", []))

    def test_reject_expansion(self) -> None:
        for query in ('x" & calc', 'a$(whoami)', 'foo\nbar', '--config', 'x%PATH%'):
            with self.assertRaises(ValueError):
                peer.research_access(query, "", [])
        for host in ("*", "x.com) command(*)", "localhost", "127.0.0.1"):
            with self.assertRaises(ValueError):
                peer.research_access("", "", [host])

    @patch.object(peer.subprocess, "check_output")
    def test_session_settings_expire(self, run) -> None:
        reply = dict(status="SUCCESS", conversation_id="abc", response="ok")
        run.return_value = json.dumps(reply)
        rules = ("read_url(arxiv.org)",)
        peer.invoke("agy", "lookup", "abc", False, False, rules)
        args = run.call_args.args[0]
        settings = json.loads(args[args.index("--settings") + 1])
        self.assertEqual(settings, {"permissions": {"allow": list(rules)}})
        peer.invoke("agy", "follow up", "abc", False, False)
        self.assertNotIn("--settings", run.call_args.args[0])
        run.return_value = json.dumps(dict(reply, response=""))
        with self.assertRaises(RuntimeError):
            peer.invoke("agy", "blocked", "", False, True, rules)
