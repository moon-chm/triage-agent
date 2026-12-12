"""Where issues are read from (fixtures or GitHub) and where approved writes go (a local outbox)."""

import json
import os
import re
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

LABELS = ["bug", "feature", "question", "p0", "p1", "p2", "duplicate", "needs-info"]


class TransientError(Exception):
    """A failure worth retrying: timeout, 429 or 5xx."""


class ToolError(Exception):
    """A failure the model should be told about and not retry blindly."""


def _words(text: str) -> set:
    stop = {"the", "a", "an", "is", "are", "to", "of", "in", "on", "and", "or", "it", "i", "my", "when", "with", "for"}
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in stop and len(w) > 2}


def rank(query: str, issues: list, limit: int = 5) -> list:
    """Word-overlap search. Small and predictable, so eval results do not move under it."""
    wanted = _words(query)
    scored = []
    for issue in issues:
        title = _words(issue["title"])
        score = 2 * len(wanted & title) + len(wanted & _words(issue.get("body") or ""))
        if score:
            scored.append((score, -issue["number"], issue))
    scored.sort(reverse=True, key=lambda s: s[:2])
    return [{"number": i["number"], "title": i["title"], "state": i.get("state", "open")} for _, _, i in scored[:limit]]


class FixtureSource:
    def __init__(self, path):
        self.issues = {i["number"]: i for i in json.loads(Path(path).read_text(encoding="utf-8"))}

    def get(self, number: int) -> dict:
        if number not in self.issues:
            raise ToolError(f"Issue #{number} does not exist")
        return self.issues[number]

    def search(self, query: str) -> list:
        return rank(query, list(self.issues.values()))


class GitHubSource:
    """Read-only access to a repository through the GitHub REST API."""

    def __init__(self, repo: str):
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
            raise ValueError("repo must look like owner/name")
        self.repo = repo

    def _fetch(self, path: str):
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "triage-agent"}
        if os.getenv("GITHUB_TOKEN"):
            headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
        request = urllib.request.Request(f"https://api.github.com/repos/{self.repo}{path}", headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                raise TransientError(f"GitHub returned {e.code}") from e
            if e.code == 403 and e.headers.get("X-RateLimit-Remaining") == "0":
                raise ToolError("GitHub rate limit reached. Set GITHUB_TOKEN or wait.") from e
            raise ToolError(f"GitHub returned {e.code} for {path}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise TransientError(f"Could not reach GitHub: {e}") from e

    @staticmethod
    def _shape(raw: dict) -> dict:
        return {
            "number": raw["number"],
            "title": raw["title"],
            "body": raw.get("body") or "",
            "state": raw["state"],
            "labels": [label["name"] for label in raw.get("labels", [])],
        }

    def get(self, number: int) -> dict:
        return self._shape(self._fetch(f"/issues/{int(number)}"))

    def search(self, query: str) -> list:
        # The 100 most recently updated issues; pull requests come back from this endpoint too.
        raw = self._fetch("/issues?state=all&sort=updated&per_page=100")
        return rank(query, [self._shape(r) for r in raw if "pull_request" not in r])


class Outbox:
    """Approved writes are recorded here instead of being sent to GitHub.

    The key makes a write idempotent: replaying a step after a crash cannot apply it twice.
    """

    def __init__(self, path):
        self.path = str(path)
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS writes (key TEXT PRIMARY KEY, tool TEXT, number INTEGER, payload TEXT)")

    def _connect(self):
        return sqlite3.connect(self.path)

    def add(self, key: str, tool: str, number: int, payload) -> bool:
        db = self._connect()
        try:
            with db:
                cursor = db.execute("INSERT OR IGNORE INTO writes VALUES (?, ?, ?, ?)", (key, tool, number, json.dumps(payload)))
            return cursor.rowcount == 1
        finally:
            db.close()

    def all(self, prefix: str = "") -> list:
        db = self._connect()
        try:
            rows = db.execute("SELECT key, tool, number, payload FROM writes ORDER BY rowid").fetchall()
        finally:
            db.close()
        return [{"key": k, "tool": t, "number": n, "payload": json.loads(p)} for k, t, n, p in rows if k.startswith(prefix)]
