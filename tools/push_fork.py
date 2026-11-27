# Push this fork to a new GitHub repository.

"""Create the GitHub repository and push the fork to it.

``gh`` is not installed on this machine, so the repository is created
through the GitHub REST API instead. A personal access token is needed;
it is read from the ``GITHUB_TOKEN`` environment variable, or prompted
for if that is not set.

The push itself uses git, so the credential manager handles the
authentication for the push — the token is only needed to create the
repository.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

OWNER = "Sen-yin"
NAME = "SuperADD-GUI"
DESCRIPTION = (
    "A PyQt5 desktop application for the SuperADD class-agnostic anomaly "
    "detection model — train, inspect detections and read training "
    "reports without the command line. Fork of LukasRoom/SuperADD."
)
API = "https://api.github.com"


def token() -> str:
    """The personal access token."""
    value = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if value:
        return value.strip()
    sys.stderr.write(
        "No GITHUB_TOKEN in the environment.\n"
        "Create a token at https://github.com/settings/tokens with the "
        "'repo' scope, then run:\n"
        "    $env:GITHUB_TOKEN = 'ghp_...'\n"
    )
    sys.exit(1)


def request(method: str, path: str, tok: str, body: dict | None = None):
    """Make one API call and return the decoded JSON."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        f"{API}{path}",
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {tok}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "SuperADD-fork-push",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req) as response:
            return json.loads(response.read().decode() or "{}")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")
        raise SystemExit(f"{method} {path} failed: {exc.code}\n{detail}") from exc


def run(*args: str) -> None:
    """Run a git command, failing loudly."""
    print("+", " ".join(args))
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        sys.stderr.write(result.stdout + result.stderr)
        raise SystemExit(f"git {' '.join(args)} failed")


def main() -> int:
    tok = token()

    print(f"Checking whether {OWNER}/{NAME} exists…")
    try:
        existing = request("GET", f"/repos/{OWNER}/{NAME}", tok)
    except SystemExit:
        existing = None

    if existing:
        print(f"  it exists already (visibility: {existing.get('visibility')})")
    else:
        print("  it does not exist — creating it…")
        created = request(
            "POST",
            "/user/repos",
            tok,
            {
                "name": NAME,
                "description": DESCRIPTION,
                "private": False,
                "auto_init": False,
            },
        )
        print(f"  created: {created.get('html_url')}")

    print("\nPushing…")
    run("git", "push", "-u", "origin", "main")

    print("\nDone.")
    print(f"  https://github.com/{OWNER}/{NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
