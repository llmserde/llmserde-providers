#!/usr/bin/env python3
"""Offline tests for canary alert deduplication; no GitHub API calls."""
import contextlib
import importlib.util
import io
import json
import tempfile
from pathlib import Path
from unittest import TestCase, main, mock

here = Path(__file__).parent
spec = importlib.util.spec_from_file_location("canary_issue", here / "canary-issue.py")
alert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(alert)
spec = importlib.util.spec_from_file_location("canary", here / "check-vendor-contracts.py")
canary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(canary)

DRIFT = ["anthropic:added:speed", "vllm:added:weight_versions"]


class FakeGitHub:
    def __init__(self, issue=None, comments=()):
        self.issue, self.existing = issue, list(comments)
        self.created, self.commented = [], []

    def open_issue(self):
        return self.issue

    def comments(self, number):
        assert number == self.issue["number"]
        return self.existing + self.commented

    def create(self, body):
        self.created.append(body)
        self.issue = {"number": 1, "body": body}

    def comment(self, number, body):
        self.commented.append(body)


def quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


class AlertTests(TestCase):
    def test_creates_when_no_issue_is_open(self):
        api = FakeGitHub()
        self.assertEqual(quiet(alert.run, api, DRIFT, "run/1"), "create")
        self.assertIn(alert.fingerprint(DRIFT), api.created[0])

    def test_legacy_issue_without_marker_gets_one_update_then_silence(self):
        # Issue #1 was opened by the old step, whose body has no fingerprint.
        api = FakeGitHub({"number": 1, "body": "A published vendor contract has moved."})
        self.assertEqual(quiet(alert.run, api, DRIFT, "run/1"), "comment")
        self.assertIn("`vllm:added:weight_versions`", api.commented[0])
        for day in range(2, 5):
            self.assertEqual(quiet(alert.run, api, list(reversed(DRIFT)), f"run/{day}"), "none")
        self.assertEqual(len(api.commented), 1)

    def test_new_finding_on_open_issue_is_not_hidden(self):
        api = FakeGitHub()
        quiet(alert.run, api, DRIFT[:1], "run/1")
        self.assertEqual(quiet(alert.run, api, DRIFT, "run/2"), "comment")
        self.assertEqual(quiet(alert.run, api, DRIFT, "run/3"), "none")
        self.assertEqual(quiet(alert.run, api, ["openai:missing:usage"], "run/4"), "comment")

    def test_flapping_outage_does_not_comment(self):
        api = FakeGitHub()
        quiet(alert.run, api, DRIFT, "run/1")
        for findings in (DRIFT + ["google:unreachable:"], DRIFT, ["ollama:unreachable:"]):
            self.assertEqual(quiet(alert.run, api, findings, "run"), "none")
        self.assertEqual(api.commented, [])

    def test_partial_outage_keeps_last_known_findings_and_does_not_comment(self):
        api = FakeGitHub()
        quiet(alert.run, api, DRIFT, "run/1")
        flap = ["anthropic:unreachable:", "vllm:added:weight_versions"]
        for run_id, findings in enumerate((flap, DRIFT, flap, flap, DRIFT), start=2):
            self.assertEqual(quiet(alert.run, api, findings, f"run/{run_id}"), "none")
        self.assertEqual(api.commented, [])

    def test_partial_outage_still_reports_real_changes_and_carries_state(self):
        api = FakeGitHub()
        quiet(alert.run, api, DRIFT, "run/1")
        # vllm drift resolved while anthropic is unreachable: a real change.
        self.assertEqual(quiet(alert.run, api, ["anthropic:unreachable:"], "run/2"), "comment")
        self.assertIn("`anthropic:added:speed` (last known; source unreachable)", api.commented[0])
        self.assertEqual(quiet(alert.run, api, ["anthropic:unreachable:"], "run/3"), "none")
        # Recovery with unchanged drift is silent; recovery that clears it is not.
        self.assertEqual(quiet(alert.run, api, ["anthropic:added:speed"], "run/4"), "none")
        self.assertEqual(quiet(alert.run, api, ["anthropic:removed:x"], "run/5"), "comment")

    def test_outage_alone_still_opens_an_issue_when_none_is_open(self):
        api = FakeGitHub()
        self.assertEqual(quiet(alert.run, api, ["google:unreachable:"], "run/1"), "create")
        self.assertIn("vendor-canary-fingerprint: none", api.created[0])

    def test_latest_marker_wins(self):
        a, b = alert.fingerprint(DRIFT[:1]), alert.fingerprint(DRIFT)
        texts = [f"<!-- vendor-canary-fingerprint: {a} -->", f"x <!-- vendor-canary-fingerprint: {b} -->"]
        self.assertEqual(alert.last_fingerprint(texts), b)
        self.assertIsNone(alert.last_fingerprint(["no marker"]))

    def test_sdk_type_changes_and_missing_declarations_update_an_open_issue(self):
        api = FakeGitHub()
        old = {"ToolCall": {"id": "string,omitempty"}}
        quiet(alert.run, api, DRIFT, "initial")
        for spelling in ("string", "int"):
            items = canary.sdk_findings("ollama", old, {"ToolCall": {"id": spelling}})
            self.assertEqual(quiet(alert.run, api, items, "changed"), "comment")
            self.assertEqual(quiet(alert.run, api, items, "unchanged"), "none")
        self.assertEqual(quiet(alert.run, api, ["ollama_sdk:unreachable:"], "down"), "none")
        self.assertEqual(quiet(alert.run, api, ["ollama_sdk:unparseable:ToolCall"], "moved"), "comment")

    def test_checker_report_spells_findings_for_the_alert(self):
        baseline = {"anthropic": {"unmodelled_fields": ["old"]}}
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "report.json"
            base = Path(tmp) / "baseline.json"
            base.write_text(json.dumps(baseline))
            sources = {"anthropic": ["u"], "vllm": ["v"]}
            corpus = "    new_field: int\n" + " ".join(canary.REQUIRED["anthropic"])
            with mock.patch.object(canary, "SOURCES", sources), mock.patch.object(canary, "SDK_SCOPES", {}), \
                 mock.patch.object(canary, "BASELINE", base), \
                 mock.patch.object(canary, "fetch", side_effect=lambda url: corpus if url == "u" else None), \
                 mock.patch("sys.argv", ["canary", "--report", str(report)]), \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(canary.main(), 1)
            self.assertEqual(json.loads(report.read_text())["findings"],
                             ["anthropic:added:new_field", "anthropic:removed:old", "vllm:unreachable:"])
            self.assertEqual(json.loads(base.read_text()), baseline)


if __name__ == "__main__":
    main()
