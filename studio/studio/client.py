"""Tiny HTTP client for the studio server (stdlib only), shared by the CLI and the MCP server.
Starts the server in the background when it is not running."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

from . import config


class StudioError(RuntimeError):
    pass


def _req(method: str, path: str, body: dict | None = None, timeout: float = 30):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(config.BASE_URL + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read()).get("detail")
        except Exception:
            detail = str(e)
        raise StudioError(detail) from None


def get(path, timeout=30):
    return _req("GET", path, None, timeout)


def post(path, body=None, timeout=30):
    return _req("POST", path, body or {}, timeout)


def is_up() -> bool:
    try:
        get("/api/status", timeout=3)
        return True
    except Exception:
        return False


def ensure_server(wait: float = 90) -> None:
    """Start the server (detached, no window) if needed, then wait for it."""
    if is_up():
        return
    py = str(config.TRELLIS_PYTHON)
    if not os.path.exists(py):
        raise StudioError(f"Python du studio introuvable : {py}. Lance d'abord l'installation.")
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = open(config.LOG_DIR / "server.log", "a", encoding="utf-8")
    env = dict(os.environ)
    env.update({
        "PYTHONNOUSERSITE": "1",
        "SETUPTOOLS_USE_DISTUTILS": "stdlib",
        "HF_HOME": str(config.TRELLIS_CODE / "models"),
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
        "PYTHONIOENCODING": "utf-8",
    })
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    subprocess.Popen([py, "-m", "studio.server"], cwd=str(config.STUDIO_DIR), stdout=log, stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, env=env, creationflags=flags, close_fds=True)
    t0 = time.time()
    while time.time() - t0 < wait:
        if is_up():
            return
        time.sleep(1)
    raise StudioError(f"Le serveur du studio ne démarre pas (voir {config.LOG_DIR / 'server.log'}).")


def wait_job(job_id: str, timeout: float | None = None, on_update=None) -> dict:
    t0 = time.time()
    last = None
    while True:
        job = get(f"/api/jobs/{job_id}?wait=20", timeout=40)
        if on_update and (job["status"], round(job["progress"], 2), job["stage"]) != last:
            last = (job["status"], round(job["progress"], 2), job["stage"])
            on_update(job)
        if job["status"] in ("done", "error", "cancelled"):
            return job
        if timeout is not None and time.time() - t0 > timeout:
            return job
