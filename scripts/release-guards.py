#!/usr/bin/env python3
"""Read-only publication guards. No retries, publishing, or settings changes.

GitHub REST workflow jobs API (2026-03-10), reviewed 2026-09-07:
https://docs.github.com/en/rest/actions/workflow-jobs
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request

COMMON = {"msrv": ["Build on MSRV"], "supply-chain": ["cargo-deny"],
          "Workflow files lint": ["Release plan validator regressions"]}
REQUIRED = {
    "llmserde": {**COMMON, "fuzz": ["Fuzz each target briefly", "Every crash must be promoted to a corpus vector"],
        **{name: ["Test", "Clippy", "Doc"] for name in ["test", "test (all-providers)", "test (all-providers,json5)", "test (all-providers,json5,schema)"]}},
    "llmserde-providers": {**COMMON, "fuzz": ["Fuzz provider deserialization"],
        "conformance-tooling": ["Verify case schema parity", "Test review controls", "Test conformance replay"],
        "sdk-replay": ["Replay actual SDK and discriminate broken SDK outputs", "Validate scoped SDK evidence"],
        "vendor-baseline": ["Vendor contract baseline", "Conformance index is current", "The corpus is replayable outside this crate"],
        **{name: ["Test", "Clippy", "Doc"] for name in ["test", "test (all-providers)", "test (all-providers,schema)"]}},
    "llmserde-bindings": {"python": ["Build and test", "Clippy"], "node": ["Build and test", "Clippy"],
        "msrv": ["Build both bindings on MSRV"], "Workflow files lint": ["Release plan validator regressions"]},
}


def verify_ci(run, jobs, sha, package):
    if run.get("head_sha") != sha or run.get("event") != "push" or run.get("path") != ".github/workflows/ci.yml":
        raise ValueError("CI must be the push workflow for this exact source SHA")
    if run.get("status") != "completed" or run.get("conclusion") != "success":
        raise ValueError("candidate CI has not completed successfully; rerun release after CI passes")
    names = [job.get("name") for job in jobs]
    required = REQUIRED[package]
    if len(names) != len(set(names)) or set(names) != set(required):
        raise ValueError("CI jobs differ from the required matrix; missing, filtered or duplicate jobs")
    for job in jobs:
        if job.get("head_sha") != sha or job.get("status") != "completed" or job.get("conclusion") != "success":
            raise ValueError(f"CI job {job.get('name')} is not a successful exact-source job")
        steps = {step["name"]: step for step in job.get("steps", [])}
        for name in required[job["name"]]:
            if steps.get(name, {}).get("conclusion") != "success" or steps[name].get("status") != "completed":
                raise ValueError(f"required step {job['name']}/{name} was not executed successfully")
    return {"source_sha": sha, "ci_run_id": run["id"], "ci_run_attempt": run["run_attempt"],
            "ci_url": run["html_url"], "required_jobs": sorted(required)}


def verify_asset(name, local, remote):
    if hashlib.sha256(local).digest() != hashlib.sha256(remote).digest():
        raise ValueError(f"release asset {name} already exists with different bytes; refusing overwrite")


class CredentialSafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(request, fp, code, msg, headers, newurl)
        if redirected is not None:
            # Asset downloads use signed object-storage URLs. Never forward the
            # repository credential to a redirected endpoint.
            redirected.remove_header("Authorization")
        return redirected


def api(path, *, binary=False):
    request = urllib.request.Request("https://api.github.com" + path, headers={
        "Authorization": "Bearer " + os.environ["GITHUB_TOKEN"],
        "Accept": "application/octet-stream" if binary else "application/vnd.github+json",
        "X-GitHub-Api-Version": "2026-03-10", "User-Agent": "llmserde-release-guard"})
    with urllib.request.build_opener(CredentialSafeRedirect()).open(request, timeout=30) as response:
        data = response.read(32 * 1024 * 1024 + 1)
    if len(data) > 32 * 1024 * 1024:
        raise ValueError("release guard response exceeds 32 MiB")
    return data if binary else json.loads(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["ci", "assets", "mirror-tag"])
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--tag")
    args = parser.parse_args()
    if args.mode == "mirror-tag":
        # Run after staging the generated mirror, before any remote push.
        if not args.directory or not args.tag or not args.tag.startswith("v"):
            raise ValueError("mirror tag and directory required")
        ref = "refs/tags/" + args.tag
        exists = subprocess.run(["git", "-C", str(args.directory), "rev-parse", "--verify", "--quiet", ref], capture_output=True)
        if exists.returncode == 0:
            if subprocess.run(["git", "-C", str(args.directory), "diff", "--cached", "--quiet", ref, "--"]).returncode:
                raise ValueError("existing mirror tag differs from the staged source/archive; refusing all pushes")
        elif exists.returncode != 1:
            raise ValueError("cannot inspect mirror tag")
        return
    repo = os.environ["GITHUB_REPOSITORY"]
    if repo != "llmserde/llmserde-providers":
        raise ValueError("unexpected release repository")
    base = "/repos/" + repo
    if args.mode == "ci":
        sha = os.environ["GITHUB_SHA"]
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise ValueError("expected immutable source SHA")
        runs = api(base + "/actions/workflows/ci.yml/runs?head_sha=" + sha + "&event=push&per_page=100")["workflow_runs"]
        if not runs:
            raise ValueError("no push CI evidence for this exact source SHA")
        run = max(runs, key=lambda entry: (entry["run_number"], entry["run_attempt"]))
        jobs = []
        page = 1
        while True:
            batch = api(base + f"/actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs?per_page=100&page={page}")
            jobs.extend(batch["jobs"])
            if len(jobs) >= batch["total_count"]:
                break
            if not batch["jobs"]:
                raise ValueError("incomplete CI job listing")
            page += 1
        evidence = verify_ci(run, jobs, sha, repo.split("/")[1])
        Path("publication-ci-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
        print(json.dumps(evidence))
    else:
        if not args.directory or not args.tag:
            raise ValueError("asset directory and tag required")
        try:
            release = api(base + "/releases/tags/" + urllib.parse.quote(args.tag, safe=""))
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return
            raise
        existing = {a["name"]: a for a in release["assets"]}
        for path in args.directory.iterdir():
            if path.is_file() and path.name in existing:
                asset = existing[path.name]
                remote = api(base + "/releases/assets/" + str(asset["id"]), binary=True)
                verify_asset(path.name, path.read_bytes(), remote)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(f"publication guard: {error}") from error
