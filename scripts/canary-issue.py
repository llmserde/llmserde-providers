#!/usr/bin/env python3
"""Raise or update the vendor-canary issue from a checker report, without noise.

The workflow used to return as soon as an open canary issue existed, so drift
found after the first alert never reached anyone. It now comments on the open
issue when the set of findings changes, and stays silent when a daily run finds
the same thing again.

The fingerprint covers contract findings (`missing`, `added`, `removed`, `changed`). An
unreachable source is listed in the text but does not change the fingerprint:
an outage that comes and goes would otherwise comment every day. The checker
skips comparison for an unreachable vendor, so its earlier findings vanish from
the report; each alert therefore records its effective findings, and a vendor
that is unreachable now keeps its last recorded findings instead of appearing to
have recovered. When nothing is open, any failing report opens an issue, as
before.

    python3 scripts/canary-issue.py --report canary.json --run-url URL

Needs GITHUB_TOKEN (issues: write) and GITHUB_REPOSITORY.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import urllib.request

TITLE = "Vendor contract canary failed"
LABEL = "vendor-canary"
MARKER = re.compile(r"<!-- vendor-canary-fingerprint: ([0-9a-f]{64}|none) -->")
STATE = re.compile(r"<!-- vendor-canary-findings: (\[.*?\]) -->")

GUIDANCE = [
    "- **a required field is absent** (`missing`) — decoding is about to break;",
    "  find the rename or degrade the mapping, and add a regression fixture.",
    "- **a type disappeared or moved** (`unparseable`) — check the upstream declaration and parser.",
    "- **a declaration changed** (`changed`) — inspect its type and allowed values.",
    "- **new fields appeared** (`added`) — verify retention on the relevant",
    "  decode path; an `extra` map does not establish universal preservation.",
    "  Follow `PROVIDER_MAINTENANCE.md` to promote, retain or explicitly mark",
    "  unsupported, add regression evidence, then record the reviewed state:",
    "",
    "      python3 scripts/check-vendor-contracts.py --update-baseline",
]


def vendor(finding: str) -> str:
    return finding.split(":", 1)[0]


def effective(findings: list[str], previous: list[str]) -> list[str]:
    """Current findings plus the last known contract findings of unreachable vendors."""
    unreachable = {vendor(f) for f in findings if ":unreachable:" in f}
    kept = [p for p in previous if vendor(p) in unreachable and ":unreachable:" not in p]
    return sorted(set(findings) | set(kept))


def fingerprint(findings: list[str]) -> str:
    contract = sorted(f for f in set(findings) if ":unreachable:" not in f)
    if not contract:
        return "none"
    return hashlib.sha256("\n".join(contract).encode()).hexdigest()


def last_fingerprint(texts: list[str]) -> str | None:
    """The most recent marker across the issue body and comments, in order."""
    found = None
    for text in texts:
        for match in MARKER.finditer(text or ""):
            found = match.group(1)
    return found


def last_findings(texts: list[str]) -> list[str]:
    """Effective findings recorded by the most recent alert that carries them."""
    found: list[str] = []
    for text in texts:
        for match in STATE.finditer(text or ""):
            try:
                value = json.loads(match.group(1))
            except ValueError:
                continue
            if isinstance(value, list) and all(isinstance(f, str) for f in value):
                found = value
    return found


def render(findings: list[str], run_url: str, previous: list[str] | None = None) -> str:
    merged = effective(findings, previous or [])
    lines = [f"- `{f}`" + (" (last known; source unreachable)" if f not in findings else "")
             for f in merged] or ["- (none)"]
    state = json.dumps(merged).replace(">", "\\u003e")
    return "\n".join(
        ["Findings from this run:", "", *lines, "", *GUIDANCE, "", f"Run: {run_url}",
         "", f"<!-- vendor-canary-fingerprint: {fingerprint(merged)} -->",
         f"<!-- vendor-canary-findings: {state} -->"]
    )


def plan(findings: list[str], issue: dict | None, comments: list[str]) -> tuple[str, str | None]:
    """Return ("create" | "comment" | "none", reason)."""
    if issue is None:
        return "create", None
    texts = [issue.get("body") or "", *comments]
    current = fingerprint(effective(findings, last_findings(texts)))
    previous = last_fingerprint(texts)
    if current == "none" or current == previous:
        return "none", "findings unchanged since the last recorded alert"
    return "comment", None


class GitHub:
    def __init__(self, repo: str, token: str):
        self.base = f"https://api.github.com/repos/{repo}"
        self.token = token

    def request(self, method: str, path: str, body: dict | None = None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            self.base + path, data=data, method=method,
            headers={"Authorization": f"Bearer {self.token}",
                     "Accept": "application/vnd.github+json",
                     "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as response:
            return json.loads(response.read() or b"null")

    def open_issue(self) -> dict | None:
        issues = self.request("GET", f"/issues?state=open&labels={LABEL}&per_page=100")
        return next((i for i in issues if i.get("title") == TITLE and "pull_request" not in i), None)

    def comments(self, number: int) -> list[str]:
        bodies, page = [], 1
        while True:
            batch = self.request("GET", f"/issues/{number}/comments?per_page=100&page={page}")
            bodies.extend(c.get("body") or "" for c in batch)
            if len(batch) < 100:
                return bodies
            page += 1

    def create(self, body: str) -> None:
        self.request("POST", "/issues", {"title": TITLE, "labels": [LABEL], "body": body})

    def comment(self, number: int, body: str) -> None:
        self.request("POST", f"/issues/{number}/comments", {"body": body})


def run(api, findings: list[str], run_url: str) -> str:
    issue = api.open_issue()
    comments = api.comments(issue["number"]) if issue else []
    action, reason = plan(findings, issue, comments)
    texts = [issue.get("body") or "", *comments] if issue else []
    body = render(findings, run_url, last_findings(texts))
    if action == "create":
        api.create(body)
    elif action == "comment":
        api.comment(issue["number"], body)
    else:
        print(f"no new alert: {reason}")
    return action


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", required=True, type=pathlib.Path)
    parser.add_argument("--run-url", required=True)
    args = parser.parse_args()
    # A checker that crashed before writing its report is still an alert.
    findings = (json.loads(args.report.read_text())["findings"]
                if args.report.exists() else ["canary:no_report:"])
    api = GitHub(os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"])
    print(run(api, findings, args.run_url))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
