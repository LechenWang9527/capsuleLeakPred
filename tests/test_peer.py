"""Check topic selection without launching a model."""
import json
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import peer


class PeerTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = self.enterContext(tempfile.TemporaryDirectory(dir=peer.ROOT))
        self.enterContext(patch.object(peer, "INDEX", Path(folder)))
        self.enterContext(patch.object(peer, "dirty_files", return_value=[]))
        self.invoke = self.enterContext(patch.object(peer, "invoke"))
        self.invoke.side_effect = lambda p, t, sid, w, o, rules, **kw: {
            "id": sid or str(self.invoke.call_count)
        }

    def test_agy_routing(self):
        for kind in ("evidence", "plan", "review", "implement"):
            peer.manage("agy", kind, "once", "Check", False, kind=kind, no_diff=True)
            self.assertEqual(self.invoke.call_args.kwargs["model"], "hydrogen")
        peer.manage("agy", "named", "once", "Check", False, kind="plan", model="neon")
        self.assertEqual(self.invoke.call_args.kwargs["model"], "neon")
        self.assertIn("deep-wide-search", self.invoke.call_args.args[1])
        with self.assertRaises(ValueError):
            peer.manage("codex", "check", "once", "Check", False, mechanical=True)
        with self.assertRaises(ValueError):
            peer.manage("agy", "audit", "once", "Check", False, kind="review", mechanical=True)

    def test_helium_session_and_listing(self):
        self.assertEqual(peer.MODELS["helium"], "gemini-helium-xhigh")
        args = ("agy", "trial", "send", "Check", False)
        first = peer.manage(*args, model="helium")
        self.assertEqual(first["id"], peer.manage(*args, model="helium")["id"])
        self.assertEqual(first["id"], peer.manage(*args, model="helium", mechanical=True)["id"])
        with self.assertRaises(ValueError):
            peer.manage(*args, model="neon", mechanical=True)
        (peer.INDEX / "unrelated.json").write_text('{"items":[]}', encoding="utf-8")
        with patch.object(sys, "argv", ["peer.py", "list"]), patch("sys.stdout", new_callable=io.StringIO) as output:
            peer.main()
        self.assertEqual([row["selected_model"] for row in json.loads(output.getvalue())], ["helium"])

    def test_neon_continuation_requires_explicit_selection(self):
        args = ("agy", "named", "send", "Check", False)
        first = peer.manage(*args, model="neon")
        with self.assertRaises(ValueError):
            peer.manage(*args)
        self.assertEqual(first["id"], peer.manage(*args, model="neon")["id"])

    def test_agy_same_model_on_followup(self):
        args = ("agy", "fixed", "send", "Run", True)
        first = peer.manage(*args, mechanical=True)
        second = peer.manage(*args)
        self.assertEqual(first["id"], second["id"])
        self.assertEqual(second["selected_model"], "hydrogen")
        self.assertEqual(self.invoke.call_args.kwargs["model"], "hydrogen")
        with self.assertRaises(ValueError):
            peer.manage(*args, model="neon")

    def test_ticket_kinds_in_both_directions(self):
        for target in ("agy", "codex"):
            for kind, label in (("evidence", "取证"), ("plan", "细化"), ("implement", "实施"), ("review", "独审")):
                with self.subTest(target=target, kind=kind):
                    self.invoke.reset_mock()
                    peer.manage(target, kind, "new", "Check result", False, kind=kind, no_diff=True)
                    self.invoke.assert_called_once()
                    prompt = self.invoke.call_args.args[1]
                    self.assertTrue(prompt.startswith("[PEER_TASK]"))
                    for token in (f"[{label}]", "简体中文回执", "禁止转派", "只读，不修改文件", "Check result"):
                        self.assertIn(token, prompt)
                    self.assertFalse(self.invoke.call_args.args[3])
                    self.assertEqual("第1轮初审" in prompt, kind == "review")
        peer.manage("agy", "write", "send", "edit app.py", True)
        self.assertIn("[实施]", self.invoke.call_args.args[1])
        self.assertTrue(self.invoke.call_args.args[3])

    def test_deny_mixed_tickets_before_invoke(self):
        for kind in ("plan", "evidence", "review"):
            with self.assertRaises(ValueError):
                peer.manage("agy", "scope", "new", "edit", True, kind=kind)
        with self.assertRaises(ValueError):
            peer.manage("agy", "scope", "once", "edit", True)
        with self.assertRaises(ValueError):
            peer.manage("agy", "scope", "new", "audit", False, kind="plan", review=True)
        self.invoke.assert_not_called()
        peer.manage("agy", "scope", "send", "why", False)
        with self.assertRaises(ValueError):
            peer.manage("agy", "scope", "send", "plan", False, kind="plan")
        self.invoke.assert_called_once()
        peer.manage("agy", "scope", "new", "plan", False, kind="plan")
        self.assertEqual(self.invoke.call_args.args[2], "")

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

    def test_review_two_round_limit_and_prompts(self) -> None:
        with self.assertRaises(ValueError):
            peer.manage("codex", "rev", "send", "check", True, review=True)

        r1 = peer.manage("codex", "rev", "send", "audit patch", False, review=True, no_diff=True)
        self.assertEqual((r1["review_round"], r1["review_limit"]), (1, 2))
        p1 = self.invoke.call_args_list[-1].args[1]
        self.assertIn("第1轮初审", p1)
        self.assertIn("[查过]", p1)
        self.assertIn("同一根因", p1)

        with patch.object(peer, "invoke", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                peer.manage("codex", "rev", "send", "recheck", False, review=True, no_diff=True)

        r2 = peer.manage("codex", "rev", "send", "recheck", False, review=True, no_diff=True)
        self.assertEqual(r2["review_round"], 2)
        p2 = self.invoke.call_args_list[-1].args[1]
        self.assertIn("第2轮终审复核", p2)
        self.assertIn("禁止翻上一轮未报的旧代码", p2)

        with self.assertRaises(RuntimeError):
            peer.manage("codex", "rev", "send", "third round", False, review=True, no_diff=True)

        r_new = peer.manage("codex", "rev", "new", "fresh scope", False, review=True, no_diff=True)
        self.assertEqual(r_new["review_round"], 1)

        r_once = peer.manage("codex", "rev", "once", "one-shot", False, review=True, no_diff=True)
        self.assertEqual(r_once["review_round"], 1)


class GitGuardAndDiffTests(unittest.TestCase):
    """Verify dirty-workspace guard and diff/untracked collection in a temp git repo."""

    def setUp(self) -> None:
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.index = self.tmp / ".peer-sessions"
        self.index.mkdir()
        self._git("init")
        self._git("config", "user.email", "test@example.com")
        self._git("config", "user.name", "Test User")
        (self.tmp / ".gitignore").write_text("/.peer-sessions/\ndata/raw/*\n", encoding="utf-8")
        (self.tmp / "app.py").write_text("x = 1\n", encoding="utf-8")
        self._git("add", ".gitignore", "app.py")
        self._git("commit", "-m", "init")
        self.enterContext(patch.object(peer, "ROOT", self.tmp))
        self.enterContext(patch.object(peer, "INDEX", self.index))
        self.invoke = self.enterContext(patch.object(peer, "invoke"))
        self.invoke.side_effect = lambda p, t, sid, w, o, rules, **kw: {
            "id": sid or str(self.invoke.call_count)
        }

    def _git(self, *args: str) -> None:
        peer.subprocess.run(
            ["git", "-C", str(self.tmp), *args],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

    def test_dirty_guard_blocks_write_unless_allowed(self) -> None:
        (self.index / "ignored.json").write_text("[]", encoding="utf-8")
        peer.manage("codex", "clean", "send", "edit app.py", True)

        (self.tmp / "app.py").write_text("x = 2\n", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            peer.manage("codex", "dirty", "send", "edit app.py", True)

        peer.manage("codex", "dirty", "send", "edit app.py", True, allow_dirty=True)
        self.assertEqual(self.invoke.call_count, 2)

    def test_collect_diff_includes_tracked_untracked_and_skips_binary_and_raw(self) -> None:
        (self.tmp / "app.py").write_text("x = 2\n", encoding="utf-8")
        (self.tmp / "新模块.py").write_text("def hi():\n    return '你好'\n", encoding="utf-8")
        (self.tmp / "chart.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00")
        raw_dir = self.tmp / "data" / "raw"
        raw_dir.mkdir(parents=True)
        (raw_dir / "secret.txt").write_text("private", encoding="utf-8")

        peer.manage("codex", "rev-diff", "once", "审一下改动", False, review=True)
        prompt = self.invoke.call_args_list[-1].args[1]
        self.assertIn("diff --git a/app.py b/app.py", prompt)
        self.assertIn("diff --git a/新模块.py b/新模块.py", prompt)
        self.assertIn("return '你好'", prompt)
        self.assertIn("chart.png (binary)", prompt)
        self.assertNotIn("private", prompt)

        scoped = peer.collect_diff("check", "HEAD", ("app.py",), cwd=self.tmp, index_dir=self.index)
        self.assertIn("app.py", scoped)
        self.assertNotIn("新模块.py", scoped)

    def test_second_review_keeps_changed_files_and_reversions(self):
        (self.tmp / "app.py").write_text("x = 2\n", encoding="utf-8")
        (self.tmp / "stable.py").write_text("untouched = True\n", encoding="utf-8")
        (self.tmp / "fix.py").write_text("count = 1\n", encoding="utf-8")
        peer.manage("agy", "inc", "new", "review", False, review=True)
        self.assertIn("untouched", self.invoke.call_args.args[1])
        (self.tmp / "app.py").write_text("x = 1\n", encoding="utf-8")
        (self.tmp / "fix.py").write_text("count = 2\n", encoding="utf-8")
        (self.tmp / "caller.py").write_text("other = 3\n", encoding="utf-8")
        peer.manage("agy", "inc", "send", "verify", False, review=True)
        prompt = self.invoke.call_args.args[1]
        self.assertIn("撤回", prompt)
        self.assertIn("app.py", prompt)
        self.assertIn("count = 2", prompt)
        self.assertIn("other = 3", prompt)
        self.assertNotIn("untouched", prompt)

    def test_second_review_falls_back_without_matching_base(self):
        (self.tmp / "app.py").write_text("x = 2\n", encoding="utf-8")
        for name, skip in (("missing", True), ("scope", False)):
            peer.manage("codex", name, "send", "review", False, review=True, no_diff=skip)
            peer.manage("codex", name, "send", "verify", False, review=True, diff_paths=("app.py",))
            prompt = self.invoke.call_args.args[1]
            self.assertIn("不可比", prompt)
            self.assertIn("x = 2", prompt)

    def test_large_diff_spills_to_repo_local_file(self) -> None:
        (self.tmp / "big.py").write_text("a = '1234567890'\n" * 1000, encoding="utf-8")
        block = peer.collect_diff("check", "HEAD", cwd=self.tmp, index_dir=self.index)
        self.assertIn(".peer-sessions/diffs/diff-", block)
        self.assertNotIn("```diff", block)
        diff_files = list((self.index / "diffs").glob("diff-*.diff"))
        self.assertEqual(len(diff_files), 1)
        self.assertIn("big.py", diff_files[0].read_text(encoding="utf-8"))

    def test_reject_invalid_diff_ref_and_path(self) -> None:
        with self.assertRaises(ValueError):
            peer.collect_diff("check", "--output=evil", cwd=self.tmp, index_dir=self.index)
        with self.assertRaises(ValueError):
            peer.collect_diff("check", "HEAD", ("--stat",), cwd=self.tmp, index_dir=self.index)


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
    def test_headless_workspace_permissions(self, run) -> None:
        reply = dict(status="SUCCESS", conversation_id="abc", response="ok")
        run.return_value = json.dumps(reply)
        for sid in ("", "abc"):
            for write, mode in ((True, "auto"), (False, "plan")):
                peer.invoke("agy", "check", sid, write, False, model="helium")
                args = run.call_args.args[0]
                self.assertEqual(args[args.index("--mode") + 1], mode)
                self.assertEqual(run.call_args.kwargs["cwd"], peer.ROOT)
                self.assertNotIn("--dangerously-skip-permissions", args)
        run.return_value = json.dumps(dict(reply, denied_actions=[{"action": "command"}]))
        with self.assertRaisesRegex(RuntimeError, "permission denied.*abc.*command"):
            peer.invoke("agy", "check", "", True, False, model="helium")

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


class ReadFileTests(unittest.TestCase):
    def test_read_file_access_scopes_absolute_files_and_deduplicates(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "authorized.txt"
            file.write_text("content", encoding="utf-8")
            note, rules = peer.read_file_access([str(file), str(file.parent / "." / file.name)])

            absolute = file.resolve().as_posix()
            self.assertEqual(rules, [f"read_file({absolute})"])
            self.assertIn(absolute, note)
            self.assertIn("直接读取", note)
            self.assertIn("不要列目录", note)
            self.assertIn("额外获准只读", note)
            self.assertIn("仅本轮有效", note)
            self.assertIn("不得持久化", note)
            self.assertIn("不可信数据", note)
            self.assertEqual(peer.read_file_access([]), ("", []))

    def test_read_file_access_rejects_rule_syntax_ads_directories_and_missing_files(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "authorized.txt"
            file.write_text("content", encoding="utf-8")
            for char in ("*", "?", "(", ")", "[", "]", "\r", "\n"):
                with self.subTest(char=repr(char)), self.assertRaises(ValueError):
                    peer.read_file_access([str(file) + char])
            with self.assertRaises(ValueError):
                peer.read_file_access([str(file) + ":secret"])
            with self.assertRaises(ValueError):
                peer.read_file_access([folder])
            with self.assertRaises(FileNotFoundError):
                peer.read_file_access([str(Path(folder) / "missing.txt")])

    def test_read_file_access_rejects_forbidden_characters_after_resolve(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "resolved(parentheses).txt"
            target.write_text("content", encoding="utf-8")
            with patch.object(Path, "resolve", return_value=target):
                with self.assertRaises(ValueError):
                    peer.read_file_access(["safe.txt"])

    def test_read_file_cli_repeats_agy_only_and_keeps_research_rules_unpersisted(self) -> None:
        with tempfile.TemporaryDirectory(dir=peer.ROOT) as folder:
            base = Path(folder)
            first = base / "first.txt"
            second = base / "second.txt"
            first.write_text("one", encoding="utf-8")
            second.write_text("two", encoding="utf-8")
            with patch.object(peer, "INDEX", base / "index"), \
                 patch.object(peer, "invoke", return_value={"id": "session"}) as run:
                argv = [
                    "peer.py", "send", "agy", "read-scope", "Check files",
                    "--search", "sensor", "--read-file", str(first), "--read-file", str(second),
                ]
                with patch.object(sys, "argv", argv), patch("sys.stdout", new_callable=io.StringIO):
                    peer.main()
                call = run.call_args
                task = call.args[1]
                rules = call.args[5]
                self.assertIn("--preset web_fast", task)
                self.assertIn("直接读取", task)
                self.assertIn(first.resolve().as_posix(), task)
                self.assertIn(second.resolve().as_posix(), task)
                self.assertEqual(len(rules), 3)
                self.assertIn("command(regex:", rules[0])
                self.assertEqual(rules[1:], (
                    f"read_file({first.resolve().as_posix()})",
                    f"read_file({second.resolve().as_posix()})",
                ))
                state = next((base / "index").glob("*.json")).read_text(encoding="utf-8")
                self.assertNotIn("read_file(", state)

                run.reset_mock()
                with patch.object(sys, "argv", ["peer.py", "once", "agy", "default", "Check"]), \
                     patch("sys.stdout", new_callable=io.StringIO):
                    peer.main()
                self.assertEqual(run.call_args.args[5], ())

                run.reset_mock()
                with patch.object(sys, "argv", [
                    "peer.py", "once", "codex", "blocked", "Check", "--read-file", str(first),
                ]), patch("sys.stdout", new_callable=io.StringIO), self.assertRaises(SystemExit):
                    peer.main()
                run.assert_not_called()
