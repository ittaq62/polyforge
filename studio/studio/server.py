"""Polyforge web server: REST API + web UI + library files.

Start:  python -m studio.server   (from the studio folder, with the TRELLIS.2 venv Python)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__, config

studio = None  # created in main() (never at import time: the GPU worker re-imports this package)


def get_studio():
    global studio
    if studio is None:
        from .pipeline import Studio
        studio = Studio()
    return studio


app = FastAPI(title="Polyforge", version=__version__)
@app.middleware("http")
async def revalidate_ui(request, call_next):
    """The UI files change with studio updates: make the browser revalidate them (ETag, cheap 304)."""
    response = await call_next(request)
    path = request.url.path
    if path.startswith("/static/") and not path.startswith("/static/vendor/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1", "http://localhost"],
                   allow_origin_regex=r"http://(127\.0\.0\.1|localhost)(:\d+)?", allow_methods=["*"], allow_headers=["*"])


# ------------------------------------------------------------------ models
class ConceptReq(BaseModel):
    prompt: str = ""
    style: str = config.DEFAULT_STYLE
    variants: int = Field(4, ge=1, le=8)
    seed: int | None = None
    pose: str = "auto"
    enhance: bool = True
    image_prompt: str | None = None
    asset_id: str | None = None
    overrides: dict | None = None


class ModelReq(BaseModel):
    asset_id: str
    variant: int | None = None
    quality: str = config.DEFAULT_QUALITY
    seed: int | None = None
    size_m: float | None = None
    smooth: str | None = None  # surface smoothing: none / light / medium / strong, None = auto
    export_targets: list[str] | None = None
    export_options: dict | None = None
    output_dir: str | None = None


class CreateReq(BaseModel):
    prompt: str
    style: str = config.DEFAULT_STYLE
    quality: str = config.DEFAULT_QUALITY
    variants: int = Field(2, ge=1, le=4)
    seed: int | None = None
    pose: str = "auto"
    enhance: bool = True
    image_prompt: str | None = None
    size_m: float | None = None
    smooth: str | None = None
    overrides: dict | None = None
    export_targets: list[str] | None = None
    export_options: dict | None = None
    output_dir: str | None = None


class KitReq(BaseModel):
    prompt: str
    style: str = config.DEFAULT_STYLE
    quality: str = config.DEFAULT_QUALITY
    count: int = Field(5, ge=2, le=8)
    variants: int = Field(2, ge=1, le=4)
    seed: int | None = None
    smooth: str | None = None
    export_targets: list[str] | None = None
    export_options: dict | None = None
    output_dir: str | None = None


class ImageReq(BaseModel):
    image_path: str
    name: str = "Image importée"
    prompt: str = ""
    cleanup: bool = False
    quality: str = config.DEFAULT_QUALITY
    seed: int | None = None
    size_m: float | None = 1.0
    humanoid: bool = False
    smooth: str | None = None
    export_targets: list[str] | None = None
    export_options: dict | None = None
    output_dir: str | None = None


class ExportReq(BaseModel):
    target: str
    options: dict | None = None
    output_dir: str | None = None


class RetextureReq(BaseModel):
    prompt: str
    quality: str | None = None
    seed: int | None = None
    enhance: bool = True


class SmoothReq(BaseModel):
    level: str = "medium"


class LodReq(BaseModel):
    faces: int = Field(10_000, ge=500, le=2_000_000)
    texture: int = 1024


class RigReq(BaseModel):
    animations: list[str] | None = None
    export_targets: list[str] | None = None
    export_options: dict | None = None
    output_dir: str | None = None


class AssetPatch(BaseModel):
    name: str | None = None
    favorite: bool | None = None
    size_m: float | None = None


# ------------------------------------------------------------------ helpers
def _job_response(job):
    s = get_studio()
    d = job.to_dict()
    d["queue_position"] = s.jobs.queue_position(job)
    return d


def _asset_or_404(asset_id):
    try:
        return get_studio().public(asset_id)
    except KeyError:
        raise HTTPException(404, "Création introuvable")


# ------------------------------------------------------------------ meta
@app.get("/api/status")
def status():
    s = get_studio()
    running = [j.to_dict() for j in s.jobs.list() if j.status in ("queued", "running")]
    return {
        "version": __version__,
        "worker": s.gpu.status(),
        "jobs": running,
        "engines": config.engines_status(),
        "library": str(config.LIBRARY),
    }


@app.get("/api/presets")
def presets():
    return {
        "quality": {k: {kk: vv for kk, vv in v.items()} for k, v in config.QUALITY_PRESETS.items()},
        "styles": {k: v["label"] for k, v in config.STYLE_PRESETS.items()},
        "exports": {k: v["label"] for k, v in config.EXPORT_TARGETS.items()},
        "animations": _animation_list(),
        "smooth": config.SMOOTH_LEVELS,
        "default_quality": config.DEFAULT_QUALITY,
        "default_style": config.DEFAULT_STYLE,
    }


def _animation_list():
    try:
        from .rigging import list_animations
        return list_animations()
    except Exception:
        return []


# ------------------------------------------------------------------ jobs
@app.post("/api/concept")
def concept(req: ConceptReq):
    if not req.asset_id and not req.prompt.strip():
        raise HTTPException(400, "Le prompt est vide")
    title = req.prompt[:60] if req.prompt else "Nouvelles variantes"
    return _job_response(get_studio().jobs.submit("concept", req.model_dump(), title))


@app.post("/api/model")
def model(req: ModelReq):
    _asset_or_404(req.asset_id)
    return _job_response(get_studio().jobs.submit("model", req.model_dump(), "Modèle 3D"))


@app.post("/api/create")
def create(req: CreateReq):
    if not req.prompt.strip():
        raise HTTPException(400, "Le prompt est vide")
    return _job_response(get_studio().jobs.submit("create", req.model_dump(), req.prompt[:60]))


@app.post("/api/kit")
def kit(req: KitReq):
    if not req.prompt.strip():
        raise HTTPException(400, "Décris la scène")
    return _job_response(get_studio().jobs.submit("kit", req.model_dump(), "Kit : " + req.prompt[:54]))


@app.post("/api/assets/{asset_id}/layout")
def kit_layout(asset_id: str, seed: int | None = None):
    _asset_or_404(asset_id)
    return _job_response(get_studio().jobs.submit("kit_layout", {"asset_id": asset_id, "seed": seed},
                                                  "Nouvelle disposition"))


@app.post("/api/image-to-3d")
def image_to_3d(req: ImageReq):
    if not Path(req.image_path).exists():
        raise HTTPException(400, f"Image introuvable : {req.image_path}")
    return _job_response(get_studio().jobs.submit("image_to_3d", req.model_dump(), req.name[:60]))


@app.post("/api/upload-image")
async def upload_image(file: UploadFile = File(...), name: str = Form("Image importée"), prompt: str = Form(""),
                       cleanup: bool = Form(False), quality: str = Form(config.DEFAULT_QUALITY),
                       size_m: float = Form(1.0), humanoid: bool = Form(False), seed: int | None = Form(None),
                       smooth: str | None = Form(None)):
    suffix = Path(file.filename or "image.png").suffix.lower() or ".png"
    if suffix not in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        raise HTTPException(400, "Formats acceptés : PNG, JPG, WEBP, BMP")
    up_dir = config.LIBRARY / "_uploads"
    up_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=suffix, dir=up_dir)
    with os.fdopen(fd, "wb") as f:
        shutil.copyfileobj(file.file, f)
    req = ImageReq(image_path=tmp, name=name, prompt=prompt, cleanup=cleanup, quality=quality, size_m=size_m,
                   humanoid=humanoid, seed=seed, smooth=smooth or None)
    return _job_response(get_studio().jobs.submit("image_to_3d", req.model_dump(), name[:60]))


@app.get("/api/jobs")
def jobs():
    return [_job_response(j) for j in get_studio().jobs.list()]


@app.get("/api/jobs/{job_id}")
def job(job_id: str, logs: bool = False, wait: float = 0.0):
    try:
        j = get_studio().jobs.get(job_id)
    except KeyError:
        raise HTTPException(404, "Tâche introuvable")
    if wait > 0 and j.status in ("queued", "running"):
        j.done_event.wait(timeout=min(wait, 60))
    d = j.to_dict(logs=logs)
    d["queue_position"] = get_studio().jobs.queue_position(j)
    return d


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str):
    try:
        return get_studio().jobs.cancel(job_id).to_dict()
    except KeyError:
        raise HTTPException(404, "Tâche introuvable")


# ------------------------------------------------------------------ assets
@app.get("/api/assets")
def assets():
    s = get_studio()
    return [s.lib.public(a) for a in s.lib.list()]


@app.get("/api/assets/{asset_id}")
def asset(asset_id: str):
    return _asset_or_404(asset_id)


@app.patch("/api/assets/{asset_id}")
def patch_asset(asset_id: str, req: AssetPatch):
    _asset_or_404(asset_id)
    changes = {k: v for k, v in req.model_dump().items() if v is not None}
    get_studio().lib.update(asset_id, **changes)
    return _asset_or_404(asset_id)


@app.delete("/api/assets/{asset_id}")
def delete_asset(asset_id: str):
    try:
        where = get_studio().lib.delete(asset_id)
    except KeyError:
        raise HTTPException(404, "Création introuvable")
    return {"ok": True, "moved_to": where}


@app.post("/api/assets/{asset_id}/restore")
def restore_asset(asset_id: str):
    try:
        get_studio().lib.restore(asset_id)
    except KeyError:
        raise HTTPException(404, "Introuvable dans la corbeille")
    return _asset_or_404(asset_id)


@app.post("/api/assets/{asset_id}/export")
def export(asset_id: str, req: ExportReq):
    _asset_or_404(asset_id)
    if req.target not in config.EXPORT_TARGETS:
        raise HTTPException(400, f"Cible inconnue : {req.target}")
    params = {"asset_id": asset_id, **req.model_dump()}
    return _job_response(get_studio().jobs.submit("export", params, f"Export {req.target}"))


@app.post("/api/assets/{asset_id}/retexture")
def retexture(asset_id: str, req: RetextureReq):
    _asset_or_404(asset_id)
    if not req.prompt.strip():
        raise HTTPException(400, "Décris la nouvelle texture")
    return _job_response(get_studio().jobs.submit("retexture", {"asset_id": asset_id, **req.model_dump()},
                                                  f"Retexture : {req.prompt[:40]}"))


@app.post("/api/assets/{asset_id}/lod")
def lod(asset_id: str, req: LodReq):
    _asset_or_404(asset_id)
    return _job_response(get_studio().jobs.submit("lod", {"asset_id": asset_id, **req.model_dump()},
                                                  f"Optimisation {req.faces} faces"))


@app.post("/api/assets/{asset_id}/smooth")
def smooth(asset_id: str, req: SmoothReq):
    _asset_or_404(asset_id)
    if req.level not in config.SMOOTH_LEVELS:
        raise HTTPException(400, f"Niveau de lissage inconnu : {req.level}")
    return _job_response(get_studio().jobs.submit("smooth", {"asset_id": asset_id, **req.model_dump()},
                                                  f"Lissage de la surface ({config.SMOOTH_LEVELS[req.level].lower()})"))


@app.post("/api/assets/{asset_id}/rig")
def rig(asset_id: str, req: RigReq):
    _asset_or_404(asset_id)
    return _job_response(get_studio().jobs.submit("rig", {"asset_id": asset_id, **req.model_dump()}, "Rig + animations"))


@app.post("/api/assets/{asset_id}/open-folder")
def open_folder(asset_id: str):
    d = get_studio().lib.dir(asset_id)
    if not d.exists():
        raise HTTPException(404, "Dossier introuvable")
    os.startfile(str(d))  # noqa: S606 - local desktop app
    return {"ok": True}


@app.post("/api/unload")
def unload():
    return _job_response(get_studio().jobs.submit("unload", {}, "Libérer la mémoire GPU"))


@app.post("/api/shutdown")
def shutdown():
    def _bye():
        time.sleep(0.5)
        try:
            get_studio().gpu.stop()
        finally:
            os._exit(0)
    threading.Thread(target=_bye, daemon=True).start()
    return {"ok": True}


# ------------------------------------------------------------------ static
config.LIBRARY.mkdir(parents=True, exist_ok=True)
app.mount("/library", StaticFiles(directory=str(config.LIBRARY)), name="library")
app.mount("/static", StaticFiles(directory=str(config.WEB_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(config.WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})


@app.exception_handler(Exception)
async def on_error(request, exc):
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})


def main():
    import argparse
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=config.HOST)
    ap.add_argument("--port", type=int, default=config.PORT)
    ap.add_argument("--open", action="store_true", help="ouvrir le navigateur")
    ap.add_argument("--preload", action="store_true", help="démarrer le processus GPU tout de suite")
    a = ap.parse_args()
    s = get_studio()
    if a.preload:
        threading.Thread(target=s.gpu.start, daemon=True).start()
    if a.open:
        threading.Timer(1.5, lambda: webbrowser.open(f"http://{a.host}:{a.port}/")).start()
    print(f"\n  Polyforge {__version__} -> http://{a.host}:{a.port}/\n", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
