"""Job queue: GPU jobs run one after the other, Blender-only jobs run beside them."""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from collections import deque
from datetime import datetime

from .worker_client import Cancelled


class Job:
    def __init__(self, kind: str, params: dict, lane: str, title: str = ""):
        self.id = uuid.uuid4().hex[:12]
        self.kind = kind
        self.params = params
        self.lane = lane
        self.title = title or kind
        self.status = "queued"          # queued | running | done | error | cancelled
        self.progress = 0.0
        self.stage = "En attente"
        self.logs: list[str] = []
        self.result = None
        self.error = None
        self.asset_id = params.get("asset_id")
        self.created = time.time()
        self.started = None
        self.finished = None
        self.cancel_event = threading.Event()
        self.done_event = threading.Event()
        self._span = (0.0, 1.0)

    # progress inside a sub-span of the whole job
    def span(self, lo: float, hi: float, stage: str | None = None):
        self._span = (lo, hi)
        if stage:
            self.stage = stage
        self.progress = max(self.progress, lo)

    def set_progress(self, p: float, msg: str | None = None):
        lo, hi = self._span
        self.progress = max(self.progress, min(1.0, lo + (hi - lo) * max(0.0, min(1.0, p))))
        if msg:
            self.stage = msg

    def log(self, msg: str):
        stamp = datetime.now().strftime("%H:%M:%S")
        self.logs.append(f"{stamp} {msg}")
        if len(self.logs) > 400:
            self.logs = self.logs[-400:]

    def check_cancel(self):
        if self.cancel_event.is_set():
            raise Cancelled("Annulé")

    def to_dict(self, logs: bool = False) -> dict:
        now = time.time()
        d = {
            "id": self.id, "kind": self.kind, "lane": self.lane, "title": self.title, "status": self.status,
            "progress": round(self.progress, 4), "stage": self.stage, "asset_id": self.asset_id,
            "result": self.result, "error": self.error, "params": self.params,
            "created": self.created, "started": self.started, "finished": self.finished,
            "elapsed": round(((self.finished or now) - self.started), 1) if self.started else 0,
        }
        if logs:
            d["logs"] = self.logs[-200:]
        return d


class JobManager:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.queues = {"gpu": deque(), "cpu": deque()}
        self.cond = threading.Condition()
        self.handlers = {}
        self.threads = []
        for lane, n in (("gpu", 1), ("cpu", 2)):
            for i in range(n):
                t = threading.Thread(target=self._loop, args=(lane,), name=f"jobs-{lane}-{i}", daemon=True)
                t.start()
                self.threads.append(t)

    def register(self, kind: str, fn, lane: str):
        self.handlers[kind] = (fn, lane)

    def submit(self, kind: str, params: dict, title: str = "") -> Job:
        fn, lane = self.handlers[kind]
        job = Job(kind, params, lane, title)
        with self.cond:
            self.jobs[job.id] = job
            self.queues[lane].append(job)
            self.cond.notify_all()
        return job

    def get(self, job_id: str) -> Job:
        return self.jobs[job_id]

    def cancel(self, job_id: str) -> Job:
        job = self.jobs[job_id]
        with self.cond:
            if job.status == "queued":
                try:
                    self.queues[job.lane].remove(job)
                except ValueError:
                    pass
                job.status = "cancelled"
                job.stage = "Annulé"
                job.finished = time.time()
                job.done_event.set()
        job.cancel_event.set()
        return job

    def queue_position(self, job: Job) -> int:
        with self.cond:
            q = list(self.queues[job.lane])
        return q.index(job) + 1 if job in q else 0

    def list(self, limit: int = 50) -> list[Job]:
        return sorted(self.jobs.values(), key=lambda j: j.created, reverse=True)[:limit]

    def _loop(self, lane: str):
        while True:
            with self.cond:
                while not self.queues[lane]:
                    self.cond.wait()
                job = self.queues[lane].popleft()
            fn, _ = self.handlers[job.kind]
            job.status = "running"
            job.started = time.time()
            job.stage = "Démarrage"
            try:
                job.result = fn(job)
                job.status = "done"
                job.progress = 1.0
                job.stage = "Terminé"
            except Cancelled:
                job.status = "cancelled"
                job.stage = "Annulé"
            except Exception as e:  # noqa: BLE001
                job.status = "error"
                job.error = str(e)
                job.stage = "Erreur"
                job.log("ERREUR : " + str(e))
                tb = getattr(e, "traceback_text", "") or traceback.format_exc()
                for line in tb.splitlines()[-30:]:
                    job.log(line)
                print(f"[job {job.id} {job.kind}] ERROR {e}\n{tb}", flush=True)
            finally:
                job.finished = time.time()
                job.done_event.set()
