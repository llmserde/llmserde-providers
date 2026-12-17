#!/usr/bin/env python3
import copy
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("publication_guard", ROOT / "scripts/release-guards.py")
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


class ReleaseGuardTests(unittest.TestCase):
    def evidence(self, package="llmserde"):
        sha = "a" * 40
        run = dict(id=1, run_attempt=1, html_url="https://github.com/llmserde/llmserde/actions/runs/1", head_sha=sha, event="push", path=".github/workflows/ci.yml", status="completed", conclusion="success")
        jobs = [dict(name=name, head_sha=sha, status="completed", conclusion="success", steps=[dict(name=step, status="completed", conclusion="success") for step in steps]) for name, steps in guard.REQUIRED[package].items()]
        return run, jobs, sha

    def test_complete_exact_source_ci(self):
        for package in guard.REQUIRED:
            run, jobs, sha = self.evidence(package)
            self.assertEqual(guard.verify_ci(run, jobs, sha, package)["source_sha"], sha)

    def test_wrong_source_workflow_event_and_incomplete_runs_refuse(self):
        for key, value in [("head_sha", "b"*40), ("path", ".github/workflows/site.yml"), ("event", "pull_request"), ("status", "in_progress"), ("conclusion", "failure")]:
            run, jobs, sha = self.evidence()
            run[key] = value
            with self.assertRaises(ValueError): guard.verify_ci(run, jobs, sha, "llmserde")

    def test_empty_filtered_duplicate_and_skipped_jobs_refuse(self):
        run, jobs, sha = self.evidence()
        for incomplete in [[], jobs[1:], jobs + [jobs[0]]]:
            with self.assertRaises(ValueError): guard.verify_ci(run, incomplete, sha, "llmserde")
        for state in ["skipped", "failure", "cancelled"]:
            bad = copy.deepcopy(jobs)
            bad[0]["conclusion"] = state
            with self.assertRaises(ValueError): guard.verify_ci(run, bad, sha, "llmserde")
        jobs[0]["head_sha"] = "b"*40
        with self.assertRaises(ValueError): guard.verify_ci(run, jobs, sha, "llmserde")

    def test_green_job_with_missing_or_skipped_substantive_step_refuses(self):
        for state in ["skipped", "failure", None]:
            run, jobs, sha = self.evidence()
            fuzz = next(job for job in jobs if job["name"] == "fuzz")
            if state is None: fuzz["steps"] = []
            else: fuzz["steps"][0]["conclusion"] = state
            with self.assertRaises(ValueError): guard.verify_ci(run, jobs, sha, "llmserde")

    def test_asset_redirect_does_not_forward_credential(self):
        import urllib.request
        request = urllib.request.Request("https://api.github.com/asset", headers={"Authorization":"Bearer sentinel"})
        redirected = guard.CredentialSafeRedirect().redirect_request(request, None, 302, "Found", {}, "https://objects.example.invalid/signed")
        self.assertIsNone(redirected.get_header("Authorization"))

    def test_divergent_asset_refuses(self):
        guard.verify_asset("corpus.tar.gz", b"same", b"same")
        with self.assertRaisesRegex(ValueError, "different bytes"):
            guard.verify_asset("corpus.tar.gz", b"new", b"old")

    def test_divergent_existing_mirror_tag_refuses_before_push(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def git(*args):
                subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)
            git("init")
            (root / "index.json").write_text("first")
            git("add", "index.json")
            git("-c", "user.name=Verifier", "-c", "user.email=verifier@example.invalid", "commit", "-m", "fixture")
            git("tag", "v0.1.0")
            command = ["python3", str(ROOT / "scripts/release-guards.py"), "mirror-tag", "--directory", str(root), "--tag", "v0.1.0"]
            self.assertEqual(subprocess.run(command, capture_output=True).returncode, 0)
            (root / "index.json").write_text("changed")
            git("add", "index.json")
            rejected = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("refusing all pushes", rejected.stderr)

if __name__ == "__main__": unittest.main()
