"""Polyforge command line.

Examples:
  polyforge-cli generate "un coffre au trésor en bois" --style stylized --export unity --out C:/MonJeu/Assets/Models
  polyforge-cli image photo.png --cleanup --name "Robot" --export godot --out ./models
  polyforge-cli export <asset_id> print --size-mm 120 --out ./impression
  polyforge-cli list
  polyforge-cli status
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from . import client, config


def _progress(job):
    pct = int(job["progress"] * 100)
    bar = "#" * (pct // 4) + "-" * (25 - pct // 4)
    msg = f"\r[{bar}] {pct:3d}%  {job['stage'][:60]:<60}"
    sys.stderr.write(msg)
    sys.stderr.flush()


def _finish(job, as_json):
    sys.stderr.write("\n")
    if job["status"] != "done":
        print(f"Échec ({job['status']}) : {job.get('error')}", file=sys.stderr)
        return 1
    res = job.get("result") or {}
    asset = res.get("asset") or {}
    if as_json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if asset:
        print(f"Création : {asset.get('name')}  (id {asset.get('id')})")
        if asset.get("model"):
            m = asset["model"]
            print(f"Modèle   : {m['path']}")
            print(f"           {m.get('triangles')} triangles, dimensions {m.get('dimensions_m')} m")
    if res.get("export"):
        exports = [res["export"]]
    else:  # only the exports made by this job, not the asset's older ones
        since = datetime.fromtimestamp(job.get("started") or 0).isoformat(timespec="seconds")
        exports = [e for e in asset.get("exports", []) if (e.get("created") or "") >= since]
    folder = Path(asset["folder"]) if asset.get("folder") else None
    for e in exports:
        paths = e.get("copied_to") or ([str(folder / f) for f in e.get("files", [])] if folder else [])
        for p in paths:
            print(f"Export {e['target']:<8}: {p}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="polyforge-cli", description="Polyforge - génération 3D locale et gratuite")
    ap.add_argument("--json", action="store_true", help="sortie JSON")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="texte -> modèle 3D")
    g.add_argument("prompt")
    g.add_argument("--style", default=config.DEFAULT_STYLE, choices=list(config.STYLE_PRESETS))
    g.add_argument("--quality", default=config.DEFAULT_QUALITY, choices=list(config.QUALITY_PRESETS))
    g.add_argument("--variants", type=int, default=2, help="images candidates (la meilleure est choisie)")
    g.add_argument("--seed", type=int)
    g.add_argument("--size", type=float, help="taille réelle du plus grand côté, en mètres")
    g.add_argument("--pose", default="auto", choices=["auto", "apose", "tpose", "free"])
    g.add_argument("--no-enhance", action="store_true", help="ne pas traduire/enrichir le prompt")
    g.add_argument("--export", action="append", default=[], choices=list(config.EXPORT_TARGETS))
    g.add_argument("--out", help="dossier où copier les exports")
    g.add_argument("--texture-max", type=int)

    k = sub.add_parser("kit", help="scène -> kit d'objets 3D assemblés")
    k.add_argument("prompt")
    k.add_argument("--count", type=int, default=5, help="nombre d'objets (2 à 8)")
    k.add_argument("--style", default=config.DEFAULT_STYLE, choices=list(config.STYLE_PRESETS))
    k.add_argument("--quality", default=config.DEFAULT_QUALITY, choices=list(config.QUALITY_PRESETS))
    k.add_argument("--seed", type=int)
    k.add_argument("--export", action="append", default=[], choices=list(config.EXPORT_TARGETS))
    k.add_argument("--out", help="dossier où copier les exports")
    k.add_argument("--texture-max", type=int)

    im = sub.add_parser("image", help="image -> modèle 3D")
    im.add_argument("image")
    im.add_argument("--name", default="Image importée")
    im.add_argument("--cleanup", action="store_true", help="nettoyer l'image avec l'IA avant la 3D")
    im.add_argument("--prompt", default="")
    im.add_argument("--quality", default=config.DEFAULT_QUALITY, choices=list(config.QUALITY_PRESETS))
    im.add_argument("--size", type=float, default=1.0)
    im.add_argument("--humanoid", action="store_true")
    im.add_argument("--export", action="append", default=[], choices=list(config.EXPORT_TARGETS))
    im.add_argument("--out")

    ex = sub.add_parser("export", help="exporter une création")
    ex.add_argument("asset_id")
    ex.add_argument("target", choices=list(config.EXPORT_TARGETS))
    ex.add_argument("--out")
    ex.add_argument("--size-mm", type=float, help="impression 3D : plus grand côté en mm")
    ex.add_argument("--texture-max", type=int)

    rt = sub.add_parser("retexture", help="changer la texture d'une création")
    rt.add_argument("asset_id")
    rt.add_argument("prompt")

    lo = sub.add_parser("optimize", help="version low-poly pour le jeu")
    lo.add_argument("asset_id")
    lo.add_argument("--faces", type=int, default=10000)
    lo.add_argument("--texture", type=int, default=1024)

    rg = sub.add_parser("rig", help="riguer et animer un personnage humanoïde")
    rg.add_argument("asset_id")
    rg.add_argument("--anim", action="append", default=None)

    sub.add_parser("list", help="lister la bibliothèque")
    sub.add_parser("status", help="état du studio")
    sub.add_parser("serve", help="démarrer le serveur s'il ne tourne pas")

    a = ap.parse_args(argv)
    try:
        client.ensure_server()
        if a.cmd == "status":
            print(json.dumps(client.get("/api/status"), indent=2, ensure_ascii=False))
            return 0
        if a.cmd == "serve":
            print(f"Polyforge : {config.BASE_URL}")
            return 0
        if a.cmd == "list":
            items = client.get("/api/assets")
            if a.json:
                print(json.dumps(items, indent=2, ensure_ascii=False))
            for it in items:
                print(f"{it['id']:<45} {it['status']:<9} {it['name']}")
            return 0
        opts = {}
        if getattr(a, "texture_max", None):
            opts["texture_max"] = a.texture_max
        if a.cmd == "generate":
            job = client.post("/api/create", {
                "prompt": a.prompt, "style": a.style, "quality": a.quality, "variants": a.variants, "seed": a.seed,
                "size_m": a.size, "pose": a.pose, "enhance": not a.no_enhance, "export_targets": a.export,
                "export_options": opts, "output_dir": a.out,
            })
        elif a.cmd == "kit":
            job = client.post("/api/kit", {
                "prompt": a.prompt, "count": a.count, "style": a.style, "quality": a.quality, "seed": a.seed,
                "export_targets": a.export, "export_options": opts, "output_dir": a.out,
            })
        elif a.cmd == "image":
            from pathlib import Path
            job = client.post("/api/image-to-3d", {
                "image_path": str(Path(a.image).resolve()), "name": a.name, "prompt": a.prompt, "cleanup": a.cleanup,
                "quality": a.quality, "size_m": a.size, "humanoid": a.humanoid, "export_targets": a.export,
                "export_options": opts, "output_dir": a.out,
            })
        elif a.cmd == "export":
            if a.size_mm:
                opts["size_mm"] = a.size_mm
            job = client.post(f"/api/assets/{a.asset_id}/export", {"target": a.target, "options": opts, "output_dir": a.out})
        elif a.cmd == "retexture":
            job = client.post(f"/api/assets/{a.asset_id}/retexture", {"prompt": a.prompt})
        elif a.cmd == "optimize":
            job = client.post(f"/api/assets/{a.asset_id}/lod", {"faces": a.faces, "texture": a.texture})
        elif a.cmd == "rig":
            job = client.post(f"/api/assets/{a.asset_id}/rig", {"animations": a.anim})
        else:
            return 2
        job = client.wait_job(job["id"], on_update=_progress)
        return _finish(job, a.json)
    except client.StudioError as e:
        print(f"Erreur : {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrompu (la tâche continue dans le studio).", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
