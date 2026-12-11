"""Server-side handle on the GPU worker process (start, call, cancel, restart)."""
from __future__ import annotations

import multiprocessing as mp
import queue
import os
import threading
import time
import uuid

from . import config


class WorkerError(RuntimeError):
    def __init__(self, message, traceback_text=""):
        super().__init__(message)
        self.traceback_text = traceback_text


class Cancelled(RuntimeError):
    pass


class GPUWorker:
    def __init__(self):
        self._ctx = mp.get_context("spawn")
        self.proc = None
        self.cmd_q = None
        self.evt_q = None
        self.lock = threading.Lock()          # one GPU operation at a time
        self.state = "stopped"                # stopped | starting | ready | busy | error
        self.info = {}
        self.last_error = None

    # ------------------------------------------------------------ lifecycle
    def _paths(self):
        return {
            "trellis_code": str(config.TRELLIS_CODE),
            "studio_dir": str(config.STUDIO_DIR),
            "klein": str(config.KLEIN_DIR),
            "birefnet": str(config.MODELS / "birefnet"),
        }

    def alive(self):
        return self.proc is not None and self.proc.is_alive()

    def start(self, timeout=600):
        if self.alive():
            return
        from .gpu_worker import worker_main
        self.state = "starting"
        self.cmd_q = self._ctx.Queue()
        self.evt_q = self._ctx.Queue()
        # PyTorch's CPU allocator on Windows (mimalloc) keeps freed memory reserved until a later allocation
        # gives it a chance to purge: after a 3D generation the worker held ~11 GB of RAM it no longer used.
        # Purging at once gives it back to Windows (read when the child process starts, which inherits it).
        os.environ.setdefault("MIMALLOC_PURGE_DELAY", "0")
        self.proc = self._ctx.Process(target=worker_main, args=(self.cmd_q, self.evt_q, self._paths()),
                                      name="polyforge-gpu", daemon=True)
        self.proc.start()
        t0 = time.time()
        while True:
            if not self.proc.is_alive():
                self.state = "error"
                raise WorkerError(f"Le processus GPU s'est arrêté au démarrage (code {self.proc.exitcode}).")
            try:
                msg = self.evt_q.get(timeout=1)
            except queue.Empty:
                if time.time() - t0 > timeout:
                    self.kill()
                    raise WorkerError("Le processus GPU ne répond pas au démarrage.")
                continue
            if msg.get("type") == "ready":
                self.info = msg.get("info", {})
                self.state = "ready"
                return
            if msg.get("type") == "fatal":
                self.state = "error"
                self.last_error = msg.get("error")
                raise WorkerError("Initialisation GPU impossible : " + str(msg.get("error")))

    def kill(self):
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.join(timeout=10)
            except Exception:
                pass
        self.proc = None
        self.state = "stopped"

    def stop(self):
        if self.alive():
            try:
                self.cmd_q.put({"op": "shutdown"})
                self.proc.join(timeout=15)
            except Exception:
                pass
        self.kill()

    # ------------------------------------------------------------ calls
    def call(self, op, args=None, on_progress=None, on_log=None, cancel_event: threading.Event | None = None,
             timeout: float | None = None):
        with self.lock:
            if not self.alive():
                self.start()
            jid = uuid.uuid4().hex
            self.state = "busy"
            self.cmd_q.put({"id": jid, "op": op, "args": args or {}})
            t0 = time.time()
            try:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        # A running CUDA kernel cannot be interrupted: stop the process, it restarts on demand.
                        self.kill()
                        raise Cancelled("Annulé")
                    if not self.proc.is_alive():
                        code = self.proc.exitcode
                        self.kill()
                        raise WorkerError(f"Le processus GPU s'est arrêté brutalement (code {code}). "
                                          "Souvent : mémoire vidéo ou RAM insuffisante.")
                    if timeout and time.time() - t0 > timeout:
                        self.kill()
                        raise WorkerError("Délai dépassé")
                    try:
                        msg = self.evt_q.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    if msg.get("id") != jid:
                        continue
                    t = msg.get("type")
                    if t == "progress" and on_progress:
                        on_progress(msg.get("p", 0.0), msg.get("msg", ""))
                    elif t == "log" and on_log:
                        on_log(msg.get("msg", ""))
                    elif t == "result":
                        return msg.get("result")
                    elif t == "error":
                        raise WorkerError(msg.get("error", "Erreur inconnue"), msg.get("traceback", ""))
            finally:
                if self.state == "busy":
                    self.state = "ready" if self.alive() else "stopped"

    def status(self):
        return {"state": self.state, "info": self.info, "last_error": self.last_error}
