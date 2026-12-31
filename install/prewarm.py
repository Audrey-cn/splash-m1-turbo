"""One bounded, idle-only project prefix request."""

import codecs
import json
import math
import os
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

IGNORED = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    "build",
    "dist",
    "target",
    ".cache",
}


def add_arguments(parser):
    parser.add_argument("project", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-load", type=float, default=1.0)
    parser.add_argument("--max-bytes", type=int, default=32768)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model")


def files(root):
    # Use Git's own nested ignore rules, including negations, even for
    # a directory without an index.
    with tempfile.TemporaryDirectory() as scratch:
        git = ["git", "-C", str(root)]
        if (
            subprocess.run(
                [*git, "rev-parse", "--is-inside-work-tree"], capture_output=True
            ).stdout.strip()
            != b"true"
        ):
            subprocess.run(["git", "init", "--bare", "-q", scratch], check=True)
            git.extend(["--git-dir", scratch, "--work-tree", str(root)])
        paths = subprocess.check_output(
            [
                *git,
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
                *(f"--exclude={name}/" for name in sorted(IGNORED)),
            ]
        )
        ignored = subprocess.run(
            [*git, "check-ignore", "--no-index", "-z", "--stdin"],
            input=paths,
            capture_output=True,
        )
        if ignored.returncode > 1:
            raise OSError("cannot check project ignore rules")
        return sorted(set(paths.split(b"\0")) - set(ignored.stdout.split(b"\0")))


def collect(root, limit):
    chunks = []
    for raw in files(root):
        path = Path(os.fsdecode(raw))
        if IGNORED.intersection(path.parts) or path.name.startswith(".env"):
            continue
        source = root / path
        if source.is_symlink() or not source.is_file() or source.resolve() != source:
            continue
        header = b"\n--- " + raw + b" ---\n"
        if len(header) >= limit:
            continue
        with source.open("rb") as stream:
            available = limit - len(header)
            data = stream.read(available + 1)
        if not data or b"\0" in data:
            continue
        try:
            # A byte cap may split the last UTF-8 character.
            chunk = (
                header.decode()
                + codecs.utf_8_decode(
                    data[:available], "strict", len(data) <= available
                )[0]
            )
        except UnicodeDecodeError:
            continue
        if len(chunk) == len(header):
            continue
        chunks.append(chunk)
        limit -= len(chunk.encode())
        if len(data) >= available:
            break
    return "".join(chunks), len(chunks)


def request(url, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120 if data else 3) as response:
        return json.load(response)


def run(args):
    if args.max_bytes <= 0 or not math.isfinite(args.max_load) or args.max_load < 0:
        raise OSError("expected positive --max-bytes and finite nonnegative --max-load")
    root = args.project.resolve()
    if not root.is_dir():
        raise OSError("expected a project directory")
    if not args.dry_run and os.getloadavg()[0] > args.max_load:
        print("Skipped: host load above limit")
        return 0
    try:
        prompt, count = collect(root, args.max_bytes)
    except subprocess.CalledProcessError as error:
        raise OSError("cannot list project files with Git") from error
    print(
        f"{'Dry run: ' if args.dry_run else ''}{count} files, {len(prompt.encode())} bytes"
    )
    if args.dry_run or not prompt:
        return 0
    url = args.url.rstrip("/")
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise OSError("expected an HTTP(S) server URL")
        status = request(url + "/status")
        if status.get("ready") is not True:
            raise OSError("server not ready")
        model = args.model or status["instance"]["model"]
        if (
            any(status.get("frontend", {}).get(k) for k in ("active", "waiting"))
            or any(
                status.get("scheduler", {}).get(k)
                for k in ("queued", "prefilling", "decoding")
            )
            or os.getloadavg()[0] > args.max_load
        ):
            print("Skipped: server or host busy")
            return 0
        request(
            url + "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 1,
            },
        )
    except (ValueError, KeyError, AttributeError) as error:
        raise OSError("invalid server URL or response") from error
    print("Prewarm complete")
    return 0
