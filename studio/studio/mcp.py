"""MCP server (stdio) so that an AI coding assistant can create real 3D assets while it builds a game.

No dependency: newline-delimited JSON-RPC 2.0 on stdin/stdout, as the MCP stdio transport specifies.
Every tool talks to the studio server over HTTP (started automatically when needed).
"""
from __future__ import annotations

import base64
import json
import sys
import threading
import time
import traceback
from pathlib import Path

from . import __version__, client, config

SERVER_NAME = "polyforge"
INSTRUCTIONS = (
    "Polyforge generates real textured 3D models (PBR GLB, FBX, STL...) locally on the user's GPU from a text "
    "prompt or an image (TRELLIS.2 + FLUX.2). Use it whenever a game or app needs a 3D asset instead of building "
    "primitives by hand. Typical flow: generate_3d_model(prompt, export_targets=[engine], output_dir=<project asset "
    "folder>) -> the files are copied into the project. One asset per call (an object, a character, a building); "
    "for a whole place use generate_scene_kit (several matching assets generated and laid out together). "
    "Generation takes ~1 min (draft), ~3 min (standard) or ~10 min (max) per asset. "
    "Look at the returned preview image to check the result; regenerate with another seed if it is wrong. "
    "Characters (humanoid) can then be rigged and animated with rig_and_animate."
)

_write_lock = threading.Lock()
_cancelled: dict = {}       # request id -> studio job id (or None)


def send(msg: dict):
    data = (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8")
    with _write_lock:
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()


def log(*a):
    print("[polyforge-mcp]", *a, file=sys.stderr, flush=True)


# ------------------------------------------------------------------ tool schemas
STYLES = list(config.STYLE_PRESETS)
QUALITIES = list(config.QUALITY_PRESETS)
TARGETS = list(config.EXPORT_TARGETS)

_export_props = {
    "export_targets": {"type": "array", "items": {"type": "string", "enum": TARGETS},
                       "description": "Formats to export right after generation: unity, unreal, godot, threejs "
                                      "(web, Draco+WebP), glb, fbx, obj, usdz, print (STL+3MF+OBJ, watertight)."},
    "output_dir": {"type": "string", "description": "Absolute folder where the exported files are copied "
                                                     "(e.g. the game's Assets/Models or public/models folder)."},
    "texture_max": {"type": "integer", "description": "Optional max texture size for exports (512-4096)."},
}
_wait_prop = {"wait_seconds": {"type": "integer", "default": 900,
                               "description": "How long to wait for the job before returning its id (then call wait_for_job)."}}

TOOLS = [
    {
        "name": "generate_3d_model",
        "description": "Create a textured 3D model from a text description (any language). Returns the asset id, "
                       "file paths and a preview image. The prompt should describe ONE object or character with "
                       "its colors/materials. Optionally exports it straight into a project folder.",
        "inputSchema": {"type": "object", "required": ["prompt"], "properties": {
            "prompt": {"type": "string", "description": "What to create, e.g. 'a wooden treasure chest with iron bands'."},
            "style": {"type": "string", "enum": STYLES, "default": "auto",
                      "description": "realistic, stylized (hand-painted game art), cartoon, anime, lowpoly, voxel, "
                                     "figurine, clay, scifi, fantasy, or auto."},
            "quality": {"type": "string", "enum": QUALITIES, "default": "standard",
                        "description": "draft (~1 min, 60k faces), standard (~3 min, 200k faces), max (~10 min, 600k faces)."},
            "size_m": {"type": "number", "description": "Real-world size of the longest side in meters (auto if omitted)."},
            "pose": {"type": "string", "enum": ["auto", "apose", "tpose", "free"], "default": "auto",
                     "description": "Characters: A-pose by default (best for rigging)."},
            "variants": {"type": "integer", "minimum": 1, "maximum": 4, "default": 2,
                         "description": "Candidate reference images; the best framed one is used."},
            "seed": {"type": "integer"},
            "enhance_prompt": {"type": "boolean", "default": True,
                               "description": "Let the local LLM translate/enrich the prompt."},
            **_export_props, **_wait_prop,
        }},
    },
    {
        "name": "generate_scene_kit",
        "description": "Create a kit of separate, matching 3D assets for a place or scene (e.g. 'a medieval "
                       "blacksmith forge'): a local LLM splits the scene into N objects, each is generated in 3D "
                       "(~3 min each in standard quality), then they are laid out into one scene GLB with separate "
                       "objects. Each object is also its own asset in the library.",
        "inputSchema": {"type": "object", "required": ["prompt"], "properties": {
            "prompt": {"type": "string", "description": "The scene or place, any language."},
            "count": {"type": "integer", "minimum": 2, "maximum": 8, "default": 5, "description": "Number of distinct objects."},
            "style": {"type": "string", "enum": STYLES, "default": "auto"},
            "quality": {"type": "string", "enum": QUALITIES, "default": "standard"},
            "seed": {"type": "integer"},
            **_export_props,
            "wait_seconds": {"type": "integer", "default": 3600,
                             "description": "How long to wait before returning the job id (then call wait_for_job)."},
        }},
    },
    {
        "name": "image_to_3d_model",
        "description": "Create a textured 3D model from an image file (photo, drawing, concept art). "
                       "Set cleanup=true for photos/drawings: the image is first redrawn as a clean 3D render.",
        "inputSchema": {"type": "object", "required": ["image_path"], "properties": {
            "image_path": {"type": "string", "description": "Absolute path of a PNG/JPG/WEBP image."},
            "name": {"type": "string"},
            "cleanup": {"type": "boolean", "default": False},
            "description": {"type": "string", "description": "Optional hints for the cleanup step."},
            "humanoid": {"type": "boolean", "default": False},
            "size_m": {"type": "number", "default": 1.0},
            "quality": {"type": "string", "enum": QUALITIES, "default": "standard"},
            **_export_props, **_wait_prop,
        }},
    },
    {
        "name": "export_3d_model",
        "description": "Export an existing asset for a target engine or 3D printing and copy the files to output_dir.",
        "inputSchema": {"type": "object", "required": ["asset_id", "target"], "properties": {
            "asset_id": {"type": "string"},
            "target": {"type": "string", "enum": TARGETS},
            "output_dir": {"type": "string"},
            "size_mm": {"type": "number", "description": "print target: longest side in millimeters (default 100)."},
            "texture_max": {"type": "integer"},
            "source": {"type": "string", "description": "File to export: the main model (default) or an optimized "
                                                        "version such as lod_10000.glb."},
            **_wait_prop,
        }},
    },
    {
        "name": "optimize_3d_model",
        "description": "Build a lighter game-ready version (target triangle count, re-baked textures, no UV damage). "
                       "Returns the new file (e.g. lod_10000.glb) usable as export source.",
        "inputSchema": {"type": "object", "required": ["asset_id"], "properties": {
            "asset_id": {"type": "string"},
            "faces": {"type": "integer", "default": 10000, "minimum": 500},
            "texture": {"type": "integer", "default": 1024, "enum": [512, 1024, 2048, 4096]},
            **_wait_prop,
        }},
    },
    {
        "name": "retexture_3d_model",
        "description": "Give an existing model new materials from a description (e.g. 'rusty and damaged', 'gold'). "
                       "The shape is kept.",
        "inputSchema": {"type": "object", "required": ["asset_id", "prompt"], "properties": {
            "asset_id": {"type": "string"}, "prompt": {"type": "string"}, **_wait_prop,
        }},
    },
    {
        "name": "rig_and_animate",
        "description": "Add a humanoid skeleton and animations (idle, walk, run, jump...) to a humanoid character, "
                       "then optionally export (the GLB/FBX contain the animations).",
        "inputSchema": {"type": "object", "required": ["asset_id"], "properties": {
            "asset_id": {"type": "string"},
            "animations": {"type": "array", "items": {"type": "string"},
                           "description": "Animation ids from studio_status().animations (default: a standard set)."},
            **_export_props, **_wait_prop,
        }},
    },
    {
        "name": "list_3d_models",
        "description": "List the assets of the studio library (most recent first).",
        "inputSchema": {"type": "object", "properties": {"search": {"type": "string"}, "limit": {"type": "integer", "default": 30}}},
    },
    {
        "name": "get_3d_model",
        "description": "Details of one asset: files, exports, dimensions, and its preview image.",
        "inputSchema": {"type": "object", "required": ["asset_id"], "properties": {"asset_id": {"type": "string"}}},
    },
    {
        "name": "wait_for_job",
        "description": "Wait for a studio job started earlier and return its result.",
        "inputSchema": {"type": "object", "required": ["job_id"], "properties": {"job_id": {"type": "string"}, **_wait_prop}},
    },
    {
        "name": "studio_status",
        "description": "State of the studio (GPU worker, running jobs, installed engines, available animations).",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


# ------------------------------------------------------------------ helpers
def _summary(asset: dict) -> dict:
    m = asset.get("model") or {}
    out = {
        "asset_id": asset["id"], "name": asset.get("name"), "status": asset.get("status"),
        "prompt": asset.get("prompt"), "image_prompt": asset.get("image_prompt"),
        "folder": asset.get("folder"),
    }
    if m:
        out["model"] = {"glb": m.get("path"), "triangles": m.get("triangles"), "dimensions_m": m.get("dimensions_m"),
                        "quality": m.get("quality"), "seed": m.get("seed"), "texture_px": m.get("texture")}
    if asset.get("lods"):
        out["optimized_versions"] = [{"file": l["file"], "triangles": l.get("triangles")} for l in asset["lods"]]
    if asset.get("rig"):
        r = asset["rig"]
        out["rig"] = {"glb": r.get("path"), "skeleton": r.get("skeleton"), "bones": r.get("bones"),
                      "animations": [c.get("name") for c in r.get("animations", [])], "warnings": r.get("warnings")}
    if asset.get("kind") == "kit":
        out["kit_items"] = [{"asset_id": it["asset_id"], "name": it["name"], "count": it["count"]}
                            for it in (asset.get("kit") or {}).get("items", [])]
    exports = []
    for e in asset.get("exports", []):
        exports.append({"target": e["target"], "files": e.get("copied_to") or e.get("paths"), "notes": e.get("notes")})
    if exports:
        out["exports"] = exports
    return out


def _thumb_content(asset: dict) -> list:
    thumb = asset.get("thumbnail")
    if not thumb:
        return []
    p = Path(asset["folder"]) / thumb
    if not p.exists() or p.stat().st_size > 3_000_000:
        return []
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    return [{"type": "image", "data": base64.b64encode(p.read_bytes()).decode(), "mimeType": mime}]


def _text(obj) -> dict:
    return {"type": "text", "text": obj if isinstance(obj, str) else json.dumps(obj, indent=2, ensure_ascii=False)}


def _run_job(job: dict, args: dict, req_id, progress_token) -> dict:
    """Wait for a studio job, reporting progress, and build the tool result."""
    _cancelled[req_id] = job["id"]
    wait = float(args.get("wait_seconds") or 900)
    last = {"p": -1}

    def on_update(j):
        if progress_token is None:
            return
        p = round(j["progress"] * 100)
        if p != last["p"]:
            last["p"] = p
            send({"jsonrpc": "2.0", "method": "notifications/progress",
                  "params": {"progressToken": progress_token, "progress": p, "total": 100, "message": j["stage"]}})

    j = client.wait_job(job["id"], timeout=wait, on_update=on_update)
    _cancelled.pop(req_id, None)
    if j["status"] in ("queued", "running"):
        return {"content": [_text({"job_id": j["id"], "status": j["status"], "progress": j["progress"], "stage": j["stage"],
                                   "message": "Still running. Call wait_for_job with this job_id."})]}
    if j["status"] != "done":
        return {"isError": True, "content": [_text({"job_id": j["id"], "status": j["status"], "error": j.get("error")})]}
    res = j.get("result") or {}
    asset = res.get("asset")
    content = []
    if asset:
        summary = _summary(asset)
        if res.get("lod"):
            summary["new_optimized_file"] = res["lod"]
        if res.get("export"):
            summary["this_export"] = {"files": res["export"].get("copied_to") or res["export"].get("files"),
                                      "notes": res["export"].get("notes")}
        content.append(_text(summary))
        content += _thumb_content(asset)
    else:
        content.append(_text(res))
    return {"content": content}


def call_tool(name: str, args: dict, req_id, progress_token):
    client.ensure_server()
    exp = {"export_targets": args.get("export_targets") or [], "output_dir": args.get("output_dir"),
           "export_options": {"texture_max": args["texture_max"]} if args.get("texture_max") else {}}
    if name == "generate_3d_model":
        job = client.post("/api/create", {
            "prompt": args["prompt"], "style": args.get("style") or "auto", "quality": args.get("quality") or "standard",
            "size_m": args.get("size_m"), "pose": args.get("pose") or "auto", "variants": args.get("variants") or 2,
            "seed": args.get("seed"), "enhance": args.get("enhance_prompt", True), **exp})
        return _run_job(job, args, req_id, progress_token)
    if name == "generate_scene_kit":
        job = client.post("/api/kit", {
            "prompt": args["prompt"], "count": args.get("count") or 5, "style": args.get("style") or "auto",
            "quality": args.get("quality") or "standard", "seed": args.get("seed"), **exp})
        return _run_job(job, dict(args, wait_seconds=args.get("wait_seconds") or 3600), req_id, progress_token)
    if name == "image_to_3d_model":
        job = client.post("/api/image-to-3d", {
            "image_path": args["image_path"], "name": args.get("name") or Path(args["image_path"]).stem,
            "cleanup": bool(args.get("cleanup")), "prompt": args.get("description") or "",
            "humanoid": bool(args.get("humanoid")), "size_m": args.get("size_m") or 1.0,
            "quality": args.get("quality") or "standard", **exp})
        return _run_job(job, args, req_id, progress_token)
    if name == "export_3d_model":
        opts = {k: args[k] for k in ("size_mm", "texture_max", "source") if args.get(k)}
        job = client.post(f"/api/assets/{args['asset_id']}/export",
                          {"target": args["target"], "options": opts, "output_dir": args.get("output_dir")})
        return _run_job(job, args, req_id, progress_token)
    if name == "optimize_3d_model":
        job = client.post(f"/api/assets/{args['asset_id']}/lod",
                          {"faces": int(args.get("faces") or 10000), "texture": int(args.get("texture") or 1024)})
        return _run_job(job, args, req_id, progress_token)
    if name == "retexture_3d_model":
        job = client.post(f"/api/assets/{args['asset_id']}/retexture", {"prompt": args["prompt"]})
        return _run_job(job, args, req_id, progress_token)
    if name == "rig_and_animate":
        job = client.post(f"/api/assets/{args['asset_id']}/rig", {"animations": args.get("animations"), **exp})
        return _run_job(job, args, req_id, progress_token)
    if name == "list_3d_models":
        items = client.get("/api/assets")
        q = (args.get("search") or "").lower()
        if q:
            items = [i for i in items if q in (i.get("name", "") + " " + (i.get("prompt") or "")).lower()]
        items = items[: int(args.get("limit") or 30)]
        return {"content": [_text([{"asset_id": i["id"], "name": i["name"], "status": i["status"],
                                    "glb": (i.get("model") or {}).get("path")} for i in items])]}
    if name == "get_3d_model":
        asset = client.get(f"/api/assets/{args['asset_id']}")
        return {"content": [_text(_summary(asset))] + _thumb_content(asset)}
    if name == "wait_for_job":
        return _run_job({"id": args["job_id"]}, args, req_id, progress_token)
    if name == "studio_status":
        st = client.get("/api/status")
        pr = client.get("/api/presets")
        st["animations"] = pr.get("animations")
        st["styles"] = pr.get("styles")
        st["export_targets"] = pr.get("exports")
        st["web_ui"] = config.BASE_URL
        return {"content": [_text(st)]}
    return {"isError": True, "content": [_text(f"Unknown tool: {name}")]}


# ------------------------------------------------------------------ JSON-RPC loop
def handle(msg: dict):
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": req_id, "result": {
            "protocolVersion": params.get("protocolVersion") or "2025-06-18",
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "title": "Polyforge", "version": __version__},
            "instructions": INSTRUCTIONS,
        }})
    elif method == "ping":
        send({"jsonrpc": "2.0", "id": req_id, "result": {}})
    elif method == "tools/list":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
    elif method == "tools/call":
        token = (params.get("_meta") or {}).get("progressToken")

        def work():
            try:
                result = call_tool(params.get("name"), params.get("arguments") or {}, req_id, token)
            except client.StudioError as e:
                result = {"isError": True, "content": [_text(f"Polyforge error: {e}")]}
            except Exception as e:  # noqa: BLE001
                log(traceback.format_exc())
                result = {"isError": True, "content": [_text(f"{type(e).__name__}: {e}")]}
            send({"jsonrpc": "2.0", "id": req_id, "result": result})

        threading.Thread(target=work, daemon=True).start()
    elif method == "notifications/cancelled":
        rid = params.get("requestId")
        job_id = _cancelled.pop(rid, None)
        if job_id:
            try:
                client.post(f"/api/jobs/{job_id}/cancel")
            except Exception:
                pass
    elif method and method.startswith("notifications/"):
        pass
    elif req_id is not None:
        send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}})


def main():
    log(f"Polyforge MCP {__version__} ready ({config.BASE_URL})")
    for raw in sys.stdin.buffer:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
            continue
        for m in (msg if isinstance(msg, list) else [msg]):
            try:
                handle(m)
            except Exception as e:  # noqa: BLE001
                log(traceback.format_exc())
                if m.get("id") is not None:
                    send({"jsonrpc": "2.0", "id": m["id"], "error": {"code": -32603, "message": str(e)}})
    time.sleep(0.2)


if __name__ == "__main__":
    main()
