"""The GUI's server: the page (gui/index.html) and a JSON API over the same library the command line uses.

It listens on the login node's loopback only, and every request carries a random token (login nodes are shared):
reach it through an SSH tunnel (`ssh -N -L 8766:127.0.0.1:8766 <login node>`) or VS Code's port forwarding.

The page is read from disk on every request (a browser reload shows changes to it); the Python code is loaded
once, so changes to it need a restart: POST /api/restart (the page's Restart button) checks that the code imports,
then replaces this process with a new one on the same port and token.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import traceback
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .context import RUNNER_DIR, Context
from .features import BACKENDS
from .plan import build_flags_known, make_plan
from .runs import list_tests, load_test
from .spec import MAIL_TYPES, JobSpec
from .submit import cancel, job_file, list_jobs, submit

PAGE = RUNNER_DIR / "gui" / "index.html"
SPEC_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


def _mail_address(context: Context) -> str:
    """A suggestion for the mail address: the repository's git user.email."""
    try:
        result = subprocess.run(["git", "-C", str(context.repo_root), "config", "user.email"], capture_output=True,
                                text=True, timeout=10)
        return result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _meta(context: Context) -> dict:
    site = context.site
    return {
        "repo": str(context.repo_root), "cluster": context.cluster, "site": site.name,
        "tests": list_tests(context.runs_dir),
        "partitions": [p.to_dict() for p in context.slurm.partitions()],
        "collections": context.slurm.collections(), "modules": context.slurm.available_modules(),
        "defaults": {"collection": site.default_collection, "launcher": site.default_launcher,
                     "partition": site.default_partition, "account": site.account,
                     "output_dir_example": site.output_dir_example, "mail_user": _mail_address(context),
                     "user": os.environ.get("USER", "")},
        "mail_types": list(MAIL_TYPES),
        "build_configs": context.build_configs, "default_build_config": context.default_build_config,
        "build_flags": build_flags_known(context.repo_root), "backends": list(BACKENDS),
        "empty_spec": JobSpec().to_dict(), "jobs_dir": str(context.jobs_dir),
    }


def make_handler(context: Context, token: str):
    class Handler(BaseHTTPRequestHandler):
        server_version = "rich-runner"

        def log_message(self, fmt, *args):  # quiet
            pass

        def _authorized(self, query) -> bool:
            if not token:
                return True
            given = self.headers.get("X-Runner-Token") or (query.get("token") or [""])[0]
            return secrets.compare_digest(given, token)

        def _send(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, status: int = 200) -> None:
            self._send(status, json.dumps(data, default=str).encode(), "application/json")

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(length) or b"{}")

        def do_GET(self):
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if not self._authorized(query):
                return self._send(HTTPStatus.FORBIDDEN, b"Open the link with ?token=... that rich-runner printed.",
                                  "text/plain")
            try:
                if url.path in ("/", "/index.html"):
                    return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                if url.path == "/api/meta":
                    return self._json(_meta(context))
                if url.path == "/api/test":
                    found = load_test(context.runs_dir, query.get("name", [""])[0], context.repo_root)
                    return self._json(found.to_dict() if found else None)
                if url.path == "/api/collection":
                    return self._json(context.slurm.collection_modules(query.get("name", [""])[0]))
                if url.path == "/api/nodes":  # the node picker: a partition's nodes, their state and features
                    name = query.get("partition", [""])[0]
                    return self._json([asdict(n) for n in context.slurm.nodes() if not name or name in n.partitions])
                if url.path == "/api/jobs":
                    return self._json(list_jobs(context))
                if url.path == "/api/job_file":
                    return self._json({"text": job_file(context, query["job"][0], query["file"][0])})
                if url.path == "/api/specs":
                    context.specs_dir.mkdir(parents=True, exist_ok=True)
                    return self._json(sorted(p.stem for p in context.specs_dir.glob("*.json")))
                if url.path == "/api/spec":
                    name = query.get("name", [""])[0]
                    if not SPEC_NAME.match(name):
                        raise ValueError("bad name")
                    return self._json(json.loads((context.specs_dir / f"{name}.json").read_text()))
                return self._send(404, b"not found", "text/plain")
            except Exception as error:  # report to the page
                return self._json({"error": str(error), "trace": traceback.format_exc()}, 500)

        def do_POST(self):
            url = urlparse(self.path)
            if not self._authorized(parse_qs(url.query)):
                return self._send(HTTPStatus.FORBIDDEN, b"forbidden", "text/plain")
            try:
                body = self._body()
                if url.path == "/api/plan":
                    return self._json(make_plan(context, JobSpec.from_dict(body["spec"])).to_dict())
                if url.path == "/api/submit":
                    result = submit(context, JobSpec.from_dict(body["spec"]),
                                    confirm_warnings=bool(body.get("confirm")), dry_run=bool(body.get("dry_run")))
                    return self._json(result.to_dict())
                if url.path == "/api/cancel":
                    return self._json({"message": cancel(context, body["job"])})
                if url.path == "/api/restart":
                    problem = _code_problem()
                    if problem:  # keep this server: a new one would not start
                        return self._json({"restarting": False, "error": "The runner's code does not load, so the "
                                           "server keeps running the old code:\n" + problem}, 500)
                    self._json({"restarting": True})
                    threading.Thread(target=_restart, args=(self.server,), daemon=True).start()
                    return None
                if url.path == "/api/specs":
                    name = body.get("name", "")
                    if not SPEC_NAME.match(name):
                        raise ValueError("Use letters, digits, '.', '_' and '-' in the name.")
                    context.specs_dir.mkdir(parents=True, exist_ok=True)
                    JobSpec.from_dict(body["spec"]).save(context.specs_dir / f"{name}.json")
                    return self._json({"saved": name})
                return self._send(404, b"not found", "text/plain")
            except Exception as error:
                return self._json({"error": str(error), "trace": traceback.format_exc()}, 500)

    return Handler


def _code_problem() -> str:
    """"" when the runner's current code imports in a fresh interpreter, else the error."""
    result = subprocess.run([sys.executable, "-c", "import richrunner.__main__, richrunner.server"],
                            cwd=str(RUNNER_DIR), env={**os.environ, "PYTHONPATH": str(RUNNER_DIR)},
                            capture_output=True, text=True, timeout=120)
    return "" if result.returncode == 0 else (result.stderr.strip()[-2000:] or "import failed")


def _restart(server: ThreadingHTTPServer) -> None:
    """Replace this process with a new runner on the same port and token (the page reconnects by itself)."""
    host, port = server.server_address[:2]
    threading.Event().wait(0.3)  # let the reply reach the page
    server.shutdown()
    server.server_close()
    os.environ["RICH_RUNNER_PORT"] = str(port)
    os.environ["PYTHONPATH"] = str(RUNNER_DIR) + (os.pathsep + os.environ["PYTHONPATH"]
                                                  if os.environ.get("PYTHONPATH") else "")
    print("\nrestarting with the current code...", flush=True)
    argv = getattr(sys, "orig_argv", None) or [sys.executable, "-m", "richrunner", *sys.argv[1:]]
    os.execv(sys.executable, [sys.executable, *argv[1:]])


def serve(context: Context, host: str = "127.0.0.1", port: int = 8766, token: bool = True) -> None:
    # a restart keeps the port and the token, so the open page keeps working
    secret = (os.environ.get("RICH_RUNNER_TOKEN") or secrets.token_urlsafe(16)) if token else ""
    os.environ["RICH_RUNNER_TOKEN"] = secret
    restarted = "RICH_RUNNER_PORT" in os.environ
    port = int(os.environ.pop("RICH_RUNNER_PORT", port))
    server = None
    for attempt in range(50 if restarted else 1):  # after a restart, wait for the old socket to close
        try:
            server = ThreadingHTTPServer((host, port), make_handler(context, secret))
            break
        except OSError:
            if not restarted:
                break
            threading.Event().wait(0.2)
    for candidate in ([] if server else range(port, port + 20)):
        try:
            server = ThreadingHTTPServer((host, candidate), make_handler(context, secret))
            break
        except OSError:
            continue
    if server is None:
        raise RuntimeError(f"no free port in {port}-{port + 19}")
    port = server.server_address[1]
    link = f"http://127.0.0.1:{port}/" + (f"?token={secret}" if secret else "")
    print(f"rich-runner GUI on {socket.gethostname()}:{port} (Ctrl+C stops it)\n")
    print(f"  1. On your computer:  ssh -N -L {port}:127.0.0.1:{port} {socket.gethostname()}")
    print(f"     (VS Code / Claude Code remote sessions forward the port by themselves)")
    print(f"  2. Open:              {link}\n", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
