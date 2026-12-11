"""Asset library on disk: one folder per creation, with a meta.json."""
from __future__ import annotations

import json
import os
import random
import re
import shutil
import string
import threading
import time
import unicodedata
from datetime import datetime
from pathlib import Path

from . import config

_lock = threading.RLock()


def slugify(text: str, max_len: int = 32) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return (text[:max_len].strip("_")) or "modele"


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Library:
    def __init__(self, root: Path = config.LIBRARY):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.trash = self.root / "_corbeille"

    # ------------------------------------------------------------ paths
    def dir(self, asset_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_\-]+", asset_id or ""):
            raise KeyError(asset_id)
        return self.root / asset_id

    def file(self, asset_id: str, name: str) -> Path:
        return self.dir(asset_id) / name

    @staticmethod
    def url(asset_id: str, name: str, version: str | float | None = None) -> str:
        u = f"/library/{asset_id}/{name}"
        return f"{u}?v={version}" if version else u

    # ------------------------------------------------------------ crud
    def create(self, name: str, **meta) -> dict:
        with _lock:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            rand = "".join(random.choices(string.ascii_lowercase + string.digits, k=4))
            asset_id = f"{stamp}-{slugify(name, 24)}-{rand}"
            d = self.root / asset_id
            d.mkdir(parents=True)
            data = {
                "id": asset_id,
                "name": name,
                "status": "concept",
                "created": now_iso(),
                "updated": now_iso(),
                "favorite": False,
                "variants": [],
                "chosen_variant": None,
                "model": None,
                "history": [],
                "exports": [],
            }
            data.update(meta)
            self.save(data)
            return data

    def load(self, asset_id: str) -> dict:
        p = self.dir(asset_id) / "meta.json"
        if not p.exists():
            raise KeyError(asset_id)
        with _lock:
            return json.loads(p.read_text(encoding="utf-8"))

    def save(self, data: dict) -> dict:
        with _lock:
            data["updated"] = now_iso()
            d = self.dir(data["id"])
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / "meta.json.tmp"
            tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, d / "meta.json")
            return data

    def update(self, asset_id: str, **changes) -> dict:
        with _lock:
            data = self.load(asset_id)
            data.update(changes)
            return self.save(data)

    def list(self) -> list[dict]:
        items = []
        for d in self.root.iterdir():
            if not d.is_dir() or d.name.startswith("_"):
                continue
            p = d / "meta.json"
            if not p.exists():
                continue
            try:
                items.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                continue
        items.sort(key=lambda m: m.get("created", ""), reverse=True)
        return items

    def delete(self, asset_id: str) -> str:
        """Move to the library's _corbeille folder (recoverable)."""
        with _lock:
            src = self.dir(asset_id)
            if not src.exists():
                raise KeyError(asset_id)
            self.trash.mkdir(exist_ok=True)
            dst = self.trash / asset_id
            if dst.exists():
                dst = self.trash / f"{asset_id}-{int(time.time())}"
            shutil.move(str(src), str(dst))
            return str(dst)

    def restore(self, asset_id: str) -> None:
        with _lock:
            src = self.trash / asset_id
            if not src.exists():
                raise KeyError(asset_id)
            shutil.move(str(src), str(self.root / asset_id))

    # ------------------------------------------------------------ public view
    def public(self, data: dict) -> dict:
        """Meta + ready-to-use URLs for the web UI / API clients."""
        aid = data["id"]
        v = data.get("updated", "").replace(":", "")
        out = dict(data)
        out["variants"] = [dict(x, url=self.url(aid, x["file"], v),
                                nobg_url=self.url(aid, x["nobg"], v) if x.get("nobg") else None)
                           for x in data.get("variants", [])]
        model = data.get("model")
        if model:
            out["model"] = dict(model, url=self.url(aid, model["file"], v),
                                path=str(self.file(aid, model["file"])))
        rig = data.get("rig")
        if rig and rig.get("file"):
            out["rig"] = dict(rig, url=self.url(aid, rig["file"], v), path=str(self.file(aid, rig["file"])))
        if model and model.get("static_file"):
            out["model"]["static_url"] = self.url(aid, model["static_file"], v)
        thumb = data.get("thumbnail")
        out["thumbnail_url"] = self.url(aid, thumb, v) if thumb else None
        out["exports"] = [dict(e, urls=[self.url(aid, f, v) for f in e.get("files", [])],
                               paths=[str(self.file(aid, f)) for f in e.get("files", [])])
                          for e in data.get("exports", [])]
        out["folder"] = str(self.dir(aid))
        return out
