"""The studio: every job kind, from a prompt to an exported, game-ready asset."""
from __future__ import annotations

import random
import shutil
import time
from datetime import datetime
from pathlib import Path

from . import blender_ops, config, prompts
from .jobs import Job, JobManager
from .library import Library, slugify
from .worker_client import GPUWorker

# Rotation (degrees, around the vertical axis) that turns TRELLIS.2's canonical front towards -Y in Blender
# (= +Z in glTF, the front direction expected by Godot, Three.js, Unity and Unreal importers).
TRELLIS_FRONT_ROTATION_Z = 0.0


class Studio:
    def __init__(self):
        config.ensure_dirs()
        self.lib = Library()
        self.gpu = GPUWorker()
        self.jobs = JobManager()
        reg = self.jobs.register
        reg("concept", self.job_concept, "gpu")
        reg("model", self.job_model, "gpu")
        reg("create", self.job_create, "gpu")
        reg("image_to_3d", self.job_image_to_3d, "gpu")
        reg("retexture", self.job_retexture, "gpu")
        reg("lod", self.job_lod, "gpu")
        reg("smooth", self.job_smooth, "gpu")
        reg("export", self.job_export, "cpu")
        reg("rig", self.job_rig, "cpu")
        reg("kit", self.job_kit, "gpu")
        reg("kit_layout", self.job_kit_layout, "cpu")
        reg("unload", self.job_unload, "gpu")

    # ================================================================== helpers
    OP_ENGINE = {"llm": "klein", "t2i": "klein", "embed": "klein", "rembg": "birefnet", "i23d": "trellis",
                 "extract": "trellis",
                 "texture": "texturing"}

    @staticmethod
    def _require(*engines: str):
        """Fail early, with a clear message, when an AI model is not installed (or still downloading)."""
        status = config.engines_status()
        missing = [config.ENGINE_LABELS.get(e, e) for e in engines if not status.get(e)]
        if missing:
            raise RuntimeError(("Pas encore installé : " + ", ".join(missing) +
                                ". Attends la fin du téléchargement ou relance Installer.bat."))

    def _gpu(self, job: Job, op: str, args: dict, lo: float, hi: float, stage: str):
        job.check_cancel()
        need = self.OP_ENGINE.get(op)
        if need:
            self._require(need)
        job.span(lo, hi, stage)
        job.log(stage)
        res = self.gpu.call(op, args, on_progress=job.set_progress, on_log=job.log, cancel_event=job.cancel_event)
        job.set_progress(1.0)
        return res

    def _blender(self, job: Job, script: str, args: dict, lo: float, hi: float, stage: str):
        job.check_cancel()
        job.span(lo, hi, stage)
        job.log(stage)

        def on_log(line):
            if line.startswith("PROGRESS "):
                try:
                    job.set_progress(float(line.split()[1]))
                except (IndexError, ValueError):
                    pass
            elif line.startswith("STAGE "):
                job.stage = line[6:].strip()
                job.log(job.stage)
            elif any(k in line for k in ("OK", "ERROR", "Error", "FAILED", "Traceback", "Warning:")):
                job.log("[blender] " + line)

        res = blender_ops.run(script, args, on_log=on_log)
        job.set_progress(1.0)
        return res

    def _analyze(self, job: Job, prompt: str, style: str, lo: float, hi: float, overrides: dict | None = None,
                 enhance: bool = True) -> dict:
        overrides = {k: v for k, v in (overrides or {}).items() if v not in (None, "")}
        if enhance:
            try:
                res = self._gpu(job, "llm", {"system": prompts.SYSTEM,
                                             "user": prompts.build_llm_request(prompt, style)},
                                lo, hi, "Compréhension et traduction du prompt")
                analysis = prompts.parse_llm_json(res.get("text", ""), prompt)
                if analysis is None:
                    job.log("Réponse du LLM illisible, prompt utilisé tel quel : " + res.get("text", "")[:300])
                    analysis = prompts.fallback_analysis(prompt)
            except Exception as e:  # the LLM is a convenience, never a blocker
                if job.cancel_event.is_set():
                    raise
                job.log(f"LLM indisponible ({e}), prompt utilisé tel quel")
                analysis = prompts.fallback_analysis(prompt)
        else:
            analysis = prompts.fallback_analysis(prompt)
        analysis.update(overrides)
        job.log(f"Analyse : {analysis}")
        return analysis

    @staticmethod
    def _seed(value) -> int:
        try:
            v = int(value)
            if v >= 0:
                return v
        except (TypeError, ValueError):
            pass
        return random.randint(0, 2**31 - 1)

    def _quality(self, name: str | None) -> dict:
        q = dict(config.QUALITY_PRESETS.get(name or config.DEFAULT_QUALITY, config.QUALITY_PRESETS["standard"]))
        q["key"] = name if name in config.QUALITY_PRESETS else config.DEFAULT_QUALITY
        return q

    @staticmethod
    def _smooth_level(asset: dict, requested: str | None) -> str:
        """Surface smoothing level: the one asked for, else chosen from the kind of object ("auto")."""
        if requested in config.SMOOTH_LEVELS:
            return requested
        category = (asset.get("analysis") or {}).get("category", "other")
        return config.SMOOTH_AUTO.get(category, config.SMOOTH_AUTO_DEFAULT)

    def public(self, asset_id: str) -> dict:
        return self.lib.public(self.lib.load(asset_id))

    # ================================================================== concept images
    def _make_variants(self, job: Job, asset: dict, n: int, seed: int, lo: float, hi: float,
                       image_prompt: str | None = None, ref_images: list | None = None,
                       steps: int = 4, prefix: str = "variant") -> list[dict]:
        aid = asset["id"]
        d = self.lib.dir(aid)
        start = len(asset.get("variants", []))
        files = [f"{prefix}_{start + i:02d}.png" for i in range(n)]
        prompt = image_prompt or asset["image_prompt"]
        res = self._gpu(job, "t2i", {
            "prompt": prompt,
            "out_paths": [str(d / f) for f in files],
            "seed": seed,
            "steps": steps,
            "ref_images": ref_images,
        }, lo, hi, f"Génération de {n} image(s) de référence")
        new = [{"file": f, "seed": r["seed"], "prompt": prompt, "created": datetime.now().isoformat(timespec="seconds")}
               for f, r in zip(files, res["images"])]
        asset = self.lib.load(aid)
        asset["variants"] = asset.get("variants", []) + new
        if not asset.get("thumbnail"):
            asset["thumbnail"] = new[0]["file"]
        self.lib.save(asset)
        return new

    def job_concept(self, job: Job):
        """prompt -> analysis -> N reference images to choose from."""
        p = job.params
        style = p.get("style") or config.DEFAULT_STYLE
        n = max(1, min(8, int(p.get("variants") or 4)))
        seed = self._seed(p.get("seed"))
        if p.get("asset_id"):  # more variants for an existing creation
            asset = self.lib.load(p["asset_id"])
            image_prompt = p.get("image_prompt") or asset["image_prompt"]
            if image_prompt != asset.get("image_prompt"):
                asset["image_prompt"] = image_prompt
                self.lib.save(asset)
        else:
            self._require("klein")
            prompt = p["prompt"].strip()
            asset = self.lib.create(prompt[:48], source="text", prompt=prompt, style=style, status="concept")
            job.asset_id = asset["id"]
            analysis = self._analyze(job, prompt, style, 0.0, 0.15, p.get("overrides"), p.get("enhance", True))
            image_prompt = p.get("image_prompt") or prompts.build_image_prompt(analysis, style, p.get("pose", "auto"))
            asset = self.lib.update(asset["id"], name=analysis.get("name_fr") or asset["name"], analysis=analysis,
                                    image_prompt=image_prompt, size_m=analysis.get("size_m", 1.0))
        job.asset_id = asset["id"]
        self._make_variants(job, asset, n, seed, 0.15, 1.0, image_prompt=image_prompt)
        return {"asset": self.public(asset["id"])}

    # ================================================================== 3D model
    def _build_model(self, job: Job, asset_id: str, variant: int | None, quality: str | None, seed,
                     lo: float = 0.0, hi: float = 1.0, size_m: float | None = None, source_image: str | None = None,
                     label: str = "Génération du modèle 3D", smooth: str | None = None):
        asset = self.lib.load(asset_id)
        d = self.lib.dir(asset_id)
        q = self._quality(quality)
        smooth = self._smooth_level(asset, smooth)
        seed = self._seed(seed)
        if source_image is None:
            if not asset.get("variants"):
                raise RuntimeError("Aucune image de référence pour cette création.")
            idx = asset.get("chosen_variant") if variant is None else int(variant)
            idx = 0 if idx is None else max(0, min(len(asset["variants"]) - 1, idx))
            source_image = asset["variants"][idx]["file"]
            asset["chosen_variant"] = idx
            self.lib.save(asset)
        def span(a, b):
            return lo + (hi - lo) * a, lo + (hi - lo) * b

        stem = Path(source_image).stem
        nobg = f"{stem}_nobg.png"
        self._gpu(job, "rembg", {"image_path": str(d / source_image), "out_path": str(d / nobg)},
                  *span(0.0, 0.04), "Détourage de l'image")
        # keep the previous model in the history
        if asset.get("model") and (d / asset["model"]["file"]).exists():
            hist = d / "history"
            hist.mkdir(exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            for f in ("model.glb", "raw.glb", "latent.npz", "thumb.png"):
                if (d / f).exists():
                    shutil.move(str(d / f), str(hist / f"{stamp}_{f}"))
            asset = self.lib.load(asset_id)
            asset.setdefault("history", []).append(dict(asset["model"], archived=stamp))
            asset["model"] = None
            self.lib.save(asset)
        self.lib.update(asset_id, status="modeling")
        t0 = time.time()
        try:
            res = self._gpu(job, "i23d", {
                "image_path": str(d / nobg),
                "out_glb": str(d / "raw.glb"),
                "out_latent": str(d / "latent.npz"),
                "seed": seed,
                "pipeline_type": q["pipeline"],
                "steps": q["steps"],
                "faces": q["faces"],
                "texture": q["texture"],
                "smooth": smooth,
            }, *span(0.04, 0.9), label)
            fin = self._blender(job, "finalize.py", {
                "input_glb": str(d / "raw.glb"),
                "output_glb": str(d / "model.glb"),
                "thumb_png": str(d / "thumb.png"),
                "size_m": size_m or asset.get("size_m") or 1.0,
                "rotate_z_deg": TRELLIS_FRONT_ROTATION_Z,
                "name": slugify(asset.get("name", "model"), 40),
            }, *span(0.9, 1.0), "Finalisation (échelle, origine, miniature)")
        except Exception:
            self.lib.update(asset_id, status="error" if not self.lib.load(asset_id).get("model") else "ready")
            raise
        model = {
            "file": "model.glb",
            "raw": "raw.glb",
            "latent": "latent.npz",
            "source_image": source_image,
            "input_image": nobg,
            "quality": q["key"],
            "pipeline": q["pipeline"],
            "seed": seed,
            "texture": q["texture"],
            "faces_target": q["faces"],
            "smooth": smooth,
            "triangles": fin.get("triangles"),
            "vertices": fin.get("vertices"),
            "dimensions_m": fin.get("dimensions_m"),
            "seconds": round(time.time() - t0, 1),
            "created": datetime.now().isoformat(timespec="seconds"),
        }
        asset = self.lib.load(asset_id)
        asset.update(model=model, status="ready", lods=[], rig=None, size_m=size_m or asset.get("size_m") or 1.0)
        if (d / "thumb.png").exists():
            asset["thumbnail"] = "thumb.png"
        self.lib.save(asset)
        job.log(f"Modèle prêt : {fin.get('triangles')} triangles, {fin.get('dimensions_m')} m")
        return asset

    def job_model(self, job: Job):
        p = job.params
        job.asset_id = p["asset_id"]
        self._build_model(job, p["asset_id"], p.get("variant"), p.get("quality"), p.get("seed"),
                          size_m=p.get("size_m"), smooth=p.get("smooth"))
        self._auto_exports(job, p)
        return {"asset": self.public(p["asset_id"])}

    def _pick_variant(self, job: Job, asset: dict, lo: float, hi: float) -> int:
        """Pick the variant whose object is whole (not touching the borders) and well framed."""
        variants = asset.get("variants", [])
        if len(variants) <= 1:
            return 0
        d = self.lib.dir(asset["id"])
        best, best_score = 0, -1e9
        for i, v in enumerate(variants):
            out = f"{Path(v['file']).stem}_nobg.png"
            r = self._gpu(job, "rembg", {"image_path": str(d / v["file"]), "out_path": str(d / out)},
                          lo + (hi - lo) * i / len(variants), lo + (hi - lo) * (i + 1) / len(variants),
                          f"Choix de la meilleure image ({i + 1}/{len(variants)})")
            x0, y0, x1, y1 = r["bbox"]
            from PIL import Image
            W, H = Image.open(d / v["file"]).size
            touches = sum([x0 <= 2, y0 <= 2, x1 >= W - 3, y1 >= H - 3])
            cov = r["coverage"]
            score = -3.0 * touches - abs(cov - 0.35)
            v["nobg"] = out
            if score > best_score:
                best, best_score = i, score
        asset["chosen_variant"] = best
        self.lib.save(asset)
        return best

    def job_create(self, job: Job):
        """One shot (CLI / MCP): prompt -> images -> best image -> 3D -> optional exports."""
        p = job.params
        style = p.get("style") or config.DEFAULT_STYLE
        prompt = p["prompt"].strip()
        self._require("klein", "birefnet", "trellis")
        asset = self.lib.create(prompt[:48], source="text", prompt=prompt, style=style, status="concept")
        job.asset_id = asset["id"]
        analysis = self._analyze(job, prompt, style, 0.0, 0.06, p.get("overrides"), p.get("enhance", True))
        image_prompt = p.get("image_prompt") or prompts.build_image_prompt(analysis, style, p.get("pose", "auto"))
        asset = self.lib.update(asset["id"], name=analysis.get("name_fr") or asset["name"], analysis=analysis,
                                image_prompt=image_prompt, size_m=p.get("size_m") or analysis.get("size_m", 1.0))
        n = max(1, min(4, int(p.get("variants") or 2)))
        self._make_variants(job, asset, n, self._seed(p.get("seed")), 0.06, 0.2)
        asset = self.lib.load(asset["id"])
        idx = self._pick_variant(job, asset, 0.2, 0.24)
        self._build_model(job, asset["id"], idx, p.get("quality"), p.get("seed"), lo=0.24, hi=0.95,
                          smooth=p.get("smooth"))
        self._auto_exports(job, p, 0.95, 1.0)
        return {"asset": self.public(asset["id"])}

    def job_image_to_3d(self, job: Job):
        p = job.params
        src = Path(p["image_path"])
        self._require("birefnet", "trellis", *(["klein"] if p.get("cleanup") else []))
        name = (p.get("name") or "Image importée").strip()
        asset = self.lib.create(name[:48], source="image", prompt=p.get("prompt", ""), style="auto",
                                status="concept", size_m=float(p.get("size_m") or 1.0),
                                analysis={"name_fr": name, "subject_en": p.get("prompt", ""), "category": p.get("category", "other"),
                                          "humanoid": bool(p.get("humanoid", False)), "size_m": float(p.get("size_m") or 1.0)})
        job.asset_id = asset["id"]
        d = self.lib.dir(asset["id"])
        upload = "upload" + (src.suffix.lower() if src.suffix else ".png")
        shutil.copy(src, d / upload)
        variants = [{"file": upload, "seed": None, "prompt": "image importée",
                     "created": datetime.now().isoformat(timespec="seconds")}]
        asset = self.lib.update(asset["id"], variants=variants, thumbnail=upload, chosen_variant=0,
                                image_prompt="")
        if p.get("cleanup"):
            what = "character" if p.get("humanoid") else "object"
            edit = prompts.CLEANUP_EDIT.format(what=what)
            if p.get("prompt"):
                edit += " " + p["prompt"]
            self._make_variants(job, asset, 1, self._seed(p.get("seed")), 0.0, 0.15, image_prompt=edit,
                                ref_images=[str(d / upload)], prefix="clean")
            asset = self.lib.load(asset["id"])
            asset["chosen_variant"] = len(asset["variants"]) - 1
            self.lib.save(asset)
        self._build_model(job, asset["id"], asset["chosen_variant"], p.get("quality"), p.get("seed"),
                          lo=0.15 if p.get("cleanup") else 0.0, hi=0.95, smooth=p.get("smooth"))
        self._auto_exports(job, p, 0.95, 1.0)
        return {"asset": self.public(asset["id"])}

    # ================================================================== retexture
    def job_retexture(self, job: Job):
        p = job.params
        aid = p["asset_id"]
        job.asset_id = aid
        asset = self.lib.load(aid)
        if not asset.get("model"):
            raise RuntimeError("Génère d'abord le modèle 3D avant de le retexturer.")
        if asset.get("kind") == "kit":
            raise RuntimeError("Retexture plutôt chaque objet du kit séparément.")
        self._require("klein", "texturing")
        d = self.lib.dir(aid)
        change_fr = p["prompt"].strip()
        change_en = change_fr
        if p.get("enhance", True):
            try:
                r = self._gpu(job, "llm", {"system": prompts.TRANSLATE_SYSTEM, "user": change_fr,
                                           "max_new_tokens": 200}, 0.0, 0.05, "Traduction de la demande")
                change_en = r.get("text", change_fr).strip() or change_fr
            except Exception as e:
                if job.cancel_event.is_set():
                    raise
                job.log(f"Traduction indisponible ({e})")
        ref = asset["model"].get("source_image") or asset["variants"][0]["file"]
        edit_prompt = prompts.RETEXTURE_EDIT.format(change=change_en)
        new = self._make_variants(job, asset, 1, self._seed(p.get("seed")), 0.05, 0.25, image_prompt=edit_prompt,
                                  ref_images=[str(d / ref)], prefix="retex")
        img = new[0]["file"]
        nobg = f"{Path(img).stem}_nobg.png"
        self._gpu(job, "rembg", {"image_path": str(d / img), "out_path": str(d / nobg)}, 0.25, 0.28, "Détourage")
        q = self._quality(p.get("quality") or asset["model"].get("quality"))
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_raw = f"raw_retex_{stamp}.glb"
        self._gpu(job, "texture", {
            "mesh_path": str(d / asset["model"]["raw"]),
            "image_path": str(d / nobg),
            "out_glb": str(d / out_raw),
            "seed": self._seed(p.get("seed")),
            "resolution": 512 if q["pipeline"] == "512" else 1024,
            "texture": q["texture"],
            "steps": q["steps"],
        }, 0.28, 0.9, "Nouvelles textures PBR")
        out_model = f"model_retex_{stamp}.glb"
        thumb = f"thumb_retex_{stamp}.png"
        fin = self._blender(job, "finalize.py", {
            "input_glb": str(d / out_raw), "output_glb": str(d / out_model), "thumb_png": str(d / thumb),
            "size_m": asset.get("size_m") or 1.0, "rotate_z_deg": TRELLIS_FRONT_ROTATION_Z,
            "name": slugify(asset.get("name", "model"), 40),
        }, 0.9, 1.0, "Finalisation")
        asset = self.lib.load(aid)
        old = dict(asset["model"])
        asset.setdefault("history", []).append(dict(old, archived=stamp))
        model = dict(old, file=out_model, raw=old["raw"], texture_prompt=change_fr, source_image=img,
                     input_image=nobg, triangles=fin.get("triangles"), vertices=fin.get("vertices"),
                     dimensions_m=fin.get("dimensions_m"), created=datetime.now().isoformat(timespec="seconds"),
                     retextured=True)
        model.pop("static_file", None)
        old_rig = asset.get("rig")
        asset.update(model=model, thumbnail=thumb, lods=[], rig=None)
        self.lib.save(asset)
        if old_rig:  # the character was rigged: rig the new version with the same animations
            from .rigging import rig
            rig(self, job, aid, old_rig.get("animation_ids"), 0.9, 1.0)
        return {"asset": self.public(aid)}

    # ================================================================== LOD / polycount
    def job_lod(self, job: Job):
        p = job.params
        aid = p["asset_id"]
        job.asset_id = aid
        asset = self.lib.load(aid)
        if not asset.get("model"):
            raise RuntimeError("Aucun modèle 3D à optimiser.")
        if asset.get("kind") == "kit":
            raise RuntimeError("Optimise plutôt chaque objet du kit séparément.")
        if asset["model"].get("retextured"):
            raise RuntimeError("Les versions optimisées se calculent sur la texture d'origine : "
                               "optimise avant de retexturer (ou exporte avec une limite de texture).")
        d = self.lib.dir(aid)
        faces = int(p.get("faces") or 10_000)
        texture = int(p.get("texture") or 1024)
        raw = f"raw_lod_{faces}.glb"
        self._gpu(job, "extract", {"latent_path": str(d / asset["model"]["latent"]), "out_glb": str(d / raw),
                                   "faces": faces, "texture": texture,
                                   "smooth": asset["model"].get("smooth", "none")}, 0.0, 0.85,
                  f"Maillage optimisé ({faces} faces, textures {texture}px)")
        out = f"lod_{faces}.glb"
        fin = self._blender(job, "finalize.py", {
            "input_glb": str(d / raw), "output_glb": str(d / out), "thumb_png": "",
            "size_m": asset.get("size_m") or 1.0, "rotate_z_deg": TRELLIS_FRONT_ROTATION_Z,
            "name": slugify(asset.get("name", "model"), 40),
        }, 0.85, 1.0, "Finalisation")
        asset = self.lib.load(aid)
        lods = [l for l in asset.get("lods", []) if l["file"] != out]
        lods.append({"file": out, "faces_target": faces, "texture": texture, "triangles": fin.get("triangles"),
                     "vertices": fin.get("vertices")})
        lods.sort(key=lambda l: l["faces_target"], reverse=True)
        asset["lods"] = lods
        self.lib.save(asset)
        return {"asset": self.public(aid), "lod": out}

    # ================================================================== surface smoothing
    def job_smooth(self, job: Job):
        """Rebuild the model from its saved latent with another surface smoothing level (same shape, same
        textures, smoother surface): fixes models made before smoothing existed without regenerating them."""
        p = job.params
        aid = p["asset_id"]
        job.asset_id = aid
        level = p.get("level") or "medium"
        if level not in config.SMOOTH_LEVELS:
            raise RuntimeError(f"Niveau de lissage inconnu : {level}")
        asset = self.lib.load(aid)
        m = asset.get("model")
        if not m:
            raise RuntimeError("Aucun modèle 3D à lisser.")
        if asset.get("kind") == "kit":
            raise RuntimeError("Lisse plutôt chaque objet du kit séparément.")
        if m.get("retextured"):
            raise RuntimeError("Le lissage se calcule sur la texture d'origine : lisse la surface avant de retexturer "
                               "(ou régénère le 3D).")
        d = self.lib.dir(aid)
        if not m.get("latent") or not (d / m["latent"]).exists():
            raise RuntimeError("Données de génération introuvables (latent.npz) : régénère le modèle 3D.")
        q = self._quality(m.get("quality"))
        faces = int(m.get("faces_target") or q["faces"])
        texture = int(m.get("texture") or q["texture"])
        tmp_raw, tmp_model, tmp_thumb = "raw_smooth_tmp.glb", "model_smooth_tmp.glb", "thumb_smooth_tmp.png"
        old_rig = asset.get("rig")
        try:
            self._gpu(job, "extract", {"latent_path": str(d / m["latent"]), "out_glb": str(d / tmp_raw),
                                       "faces": faces, "texture": texture, "smooth": level}, 0.0, 0.85,
                      f"Lissage de la surface ({config.SMOOTH_LEVELS[level].lower()})")
            fin = self._blender(job, "finalize.py", {
                "input_glb": str(d / tmp_raw), "output_glb": str(d / tmp_model), "thumb_png": str(d / tmp_thumb),
                "size_m": asset.get("size_m") or 1.0, "rotate_z_deg": TRELLIS_FRONT_ROTATION_Z,
                "name": slugify(asset.get("name", "model"), 40),
            }, 0.85, 0.9 if old_rig else 1.0, "Finalisation (échelle, origine, miniature)")
        except BaseException:  # failed or cancelled: the current model stays as it is, no leftovers
            for f in (tmp_raw, tmp_model, tmp_thumb):
                (d / f).unlink(missing_ok=True)
            raise
        # keep the previous version in the history, then put the new one in place
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        hist = d / "history"
        hist.mkdir(exist_ok=True)
        asset = self.lib.load(aid)
        old = dict(asset["model"])
        for f in {old.get("file"), old.get("static_file"), old.get("raw"), "thumb.png"} - {None}:
            if (d / f).exists():
                shutil.move(str(d / f), str(hist / f"{stamp}_{f}"))
        old_lods = asset.get("lods") or []
        for lod in old_lods:  # made from the previous surface: archived, to be made again
            for f in (lod["file"], "raw_" + lod["file"]):
                if (d / f).exists():
                    shutil.move(str(d / f), str(hist / f"{stamp}_{f}"))
        (d / tmp_raw).replace(d / "raw.glb")
        (d / tmp_model).replace(d / "model.glb")
        if (d / tmp_thumb).exists():
            (d / tmp_thumb).replace(d / "thumb.png")
        asset.setdefault("history", []).append(dict(old, archived=stamp))
        model = dict(old, file="model.glb", raw="raw.glb", smooth=level, triangles=fin.get("triangles"),
                     vertices=fin.get("vertices"), dimensions_m=fin.get("dimensions_m"),
                     created=datetime.now().isoformat(timespec="seconds"))
        model.pop("static_file", None)
        asset.update(model=model, rig=None, lods=[])
        if (d / "thumb.png").exists():
            asset["thumbnail"] = "thumb.png"
        self.lib.save(asset)
        job.log(f"Surface lissée ({config.SMOOTH_LEVELS[level]}) : {fin.get('triangles')} triangles")
        if old_lods:
            job.log(f"{len(old_lods)} version(s) optimisée(s) rangée(s) dans history/ : à refaire sur la surface lissée")
        if old_rig:  # the character was rigged: rig the new version with the same animations
            from .rigging import rig
            rig(self, job, aid, old_rig.get("animation_ids"), 0.9, 1.0)
        return {"asset": self.public(aid)}

    # ================================================================== export
    def _auto_exports(self, job: Job, p: dict, lo: float = 0.95, hi: float = 1.0):
        targets = p.get("export_targets") or []
        if isinstance(targets, str):
            targets = [targets]
        for i, t in enumerate(targets):
            self._do_export(job, job.asset_id, t, p.get("export_options") or {}, p.get("output_dir"),
                            lo + (hi - lo) * i / len(targets), lo + (hi - lo) * (i + 1) / len(targets))

    def _do_export(self, job: Job, aid: str, target: str, options: dict, output_dir: str | None,
                   lo: float, hi: float) -> dict:
        if target not in config.EXPORT_TARGETS:
            raise RuntimeError(f"Cible inconnue : {target}")
        asset = self.lib.load(aid)
        if not asset.get("model"):
            raise RuntimeError("Aucun modèle 3D à exporter.")
        d = self.lib.dir(aid)
        source = options.get("source") or asset["model"]["file"]
        if not (d / source).exists():
            raise RuntimeError(f"Fichier source introuvable : {source}")
        base = slugify(asset.get("name", "model"), 40)
        sub = f"exports/{target}" + (f"_{Path(source).stem}" if source != asset["model"]["file"] else "")
        out_dir = d / sub
        if out_dir.exists():
            shutil.rmtree(out_dir)
        res = self._blender(job, "export.py", {"input_glb": str(d / source), "target": target,
                                               "out_dir": str(out_dir), "base_name": base, "options": options},
                            lo, hi, f"Export {config.EXPORT_TARGETS[target]['label']}")
        rel = [str(Path(f).resolve().relative_to(d.resolve())).replace("\\", "/") for f in res["files"]]
        copied = []
        if output_dir:
            dest = Path(output_dir).expanduser()
            dest.mkdir(parents=True, exist_ok=True)
            for f in res["files"]:
                shutil.copy2(f, dest / Path(f).name)
                copied.append(str(dest / Path(f).name))
            job.log(f"Copié dans {dest}")
        entry = {"target": target, "files": rel, "notes": res.get("notes", []), "source": source,
                 "options": options, "created": datetime.now().isoformat(timespec="seconds"), "copied_to": copied}
        asset = self.lib.load(aid)
        asset["exports"] = [e for e in asset.get("exports", []) if not (e["target"] == target and e.get("source") == source)]
        asset["exports"].append(entry)
        self.lib.save(asset)
        return entry

    def job_export(self, job: Job):
        p = job.params
        job.asset_id = p["asset_id"]
        entry = self._do_export(job, p["asset_id"], p["target"], p.get("options") or {}, p.get("output_dir"), 0, 1)
        return {"export": entry, "asset": self.public(p["asset_id"])}

    # ================================================================== scene kits
    def _plan_kit(self, job: Job, prompt: str, style: str, n: int, lo: float, hi: float) -> dict:
        plan = None
        try:
            res = self._gpu(job, "llm", {"system": prompts.KIT_SYSTEM,
                                         "user": prompts.build_kit_request(prompt, style, n),
                                         "max_new_tokens": 1400},
                            lo, hi, "Découpage de la scène en objets")
            plan = prompts.parse_kit_json(res.get("text", ""), n)
            if plan is None:
                job.log("Plan du LLM illisible : " + res.get("text", "")[:400])
        except Exception as e:
            if job.cancel_event.is_set():
                raise
            job.log(f"LLM indisponible ({e})")
        if plan is None:
            raise RuntimeError("Impossible de découper la scène en objets (LLM). Réessaie ou reformule la scène.")
        return plan

    def job_kit(self, job: Job):
        """scene prompt -> LLM plan of N separate assets -> each asset in 3D -> assembled scene."""
        p = job.params
        style = p.get("style") or config.DEFAULT_STYLE
        n = max(2, min(8, int(p.get("count") or 5)))
        prompt = p["prompt"].strip()
        seed = self._seed(p.get("seed"))
        self._require("klein", "birefnet", "trellis")
        kit = self.lib.create(prompt[:48], source="kit", kind="kit", prompt=prompt, style=style, status="concept")
        kid = kit["id"]
        job.asset_id = kid
        plan = self._plan_kit(job, prompt, style, n, 0.0, 0.04)
        job.log("Objets : " + ", ".join(f"{it['name_fr']} x{it['count']}" for it in plan["items"]))
        self.lib.update(kid, name=plan.get("name_fr") or kit["name"], kit={"plan": plan, "items": []},
                        analysis={"name_fr": plan.get("name_fr"), "category": "scene", "humanoid": False})
        items = plan["items"]
        nv = max(1, min(4, int(p.get("variants") or 2)))
        art = plan.get("art_direction_en", "")
        # Images of every object first, then every model: the image models and TRELLIS are each loaded once
        # instead of once per object (they cannot share the card).
        children = []
        for it in items:
            child = self.lib.create(it["name_fr"], source="kit-item", prompt=it["subject_en"], style=style,
                                    status="concept", kit_id=kid)
            analysis = dict(it)
            if art:
                analysis["subject_en"] = f"{it['subject_en']}, {art}"
            image_prompt = prompts.build_image_prompt(analysis, style, "auto")
            children.append(self.lib.update(child["id"], analysis=analysis, image_prompt=image_prompt,
                                            size_m=it["size_m"]))
        try:
            self._gpu(job, "embed", {"prompts": [c["image_prompt"] for c in children]}, 0.04, 0.07,
                      "Lecture des prompts des objets")
        except Exception as e:
            if job.cancel_event.is_set():
                raise
            job.log(f"Préparation des prompts impossible ({e}) : chaque objet lira le sien")
        img_span = (0.3 - 0.07) / len(items)
        chosen = {}
        for i, (it, child) in enumerate(zip(items, children)):
            lo = 0.07 + i * img_span
            job.check_cancel()
            try:
                job.log(f"Image {i + 1}/{len(items)} : {it['name_fr']}")
                self._make_variants(job, child, nv, seed + i, lo, lo + img_span * 0.8)
                chosen[i] = self._pick_variant(job, self.lib.load(child["id"]), lo + img_span * 0.8, lo + img_span)
            except Exception as e:
                if job.cancel_event.is_set():
                    raise
                job.log(f"Échec de l'image pour {it['name_fr']} : {e}")
                self.lib.update(child["id"], status="error")
        span = (0.93 - 0.3) / len(items)
        done = []
        for i, (it, child) in enumerate(zip(items, children)):
            if i not in chosen:
                continue
            lo = 0.3 + i * span
            job.check_cancel()
            try:
                self._build_model(job, child["id"], chosen[i], p.get("quality"), seed + i, lo, lo + span,
                                  label=f"3D : {it['name_fr']} ({i + 1}/{len(items)})", smooth=p.get("smooth"))
                done.append({"asset_id": child["id"], "name": it["name_fr"], "count": it["count"],
                             "placement": it["placement"]})
            except Exception as e:
                if job.cancel_event.is_set():
                    raise
                job.log(f"Échec pour {it['name_fr']} : {e}")
                self.lib.update(child["id"], status="error")
            kit = self.lib.load(kid)
            kit["kit"]["items"] = done
            self.lib.save(kit)
        if not done:
            self.lib.update(kid, status="error")
            raise RuntimeError("Aucun objet du kit n'a pu être généré.")
        d = self.lib.dir(kid)
        asm = []
        for e in done:
            a = self.lib.load(e["asset_id"])
            asm.append({"glb": str(self.lib.dir(e["asset_id"]) / a["model"]["file"]), "name": slugify(e["name"], 40),
                        "count": e["count"], "placement": e["placement"]})
        res = self._blender(job, "assemble.py", {"items": asm, "output_glb": str(d / "scene.glb"),
                                                 "thumb_png": str(d / "thumb.png"), "seed": seed},
                            0.93, 0.98, "Assemblage de la scène")
        kit = self.lib.load(kid)
        kit.update(status="ready", thumbnail="thumb.png", model={
            "file": "scene.glb", "kind": "scene", "quality": self._quality(p.get("quality"))["key"],
            "triangles": res.get("triangles"), "objects": res.get("objects"),
            "dimensions_m": res.get("dimensions_m"), "layout": res.get("layout"),
            "created": datetime.now().isoformat(timespec="seconds"),
        })
        self.lib.save(kit)
        self._auto_exports(job, p, 0.98, 1.0)
        return {"asset": self.public(kid)}

    def job_kit_layout(self, job: Job):
        """Re-assemble an existing kit with another random layout."""
        p = job.params
        kid = p["asset_id"]
        job.asset_id = kid
        kit = self.lib.load(kid)
        if kit.get("kind") != "kit":
            raise RuntimeError("Ce n'est pas un kit de décor.")
        asm = []
        for e in kit["kit"]["items"]:
            try:
                a = self.lib.load(e["asset_id"])
            except Exception:
                continue
            if a.get("model"):
                asm.append({"glb": str(self.lib.dir(e["asset_id"]) / a["model"]["file"]),
                            "name": slugify(e["name"], 40), "count": e["count"], "placement": e["placement"]})
        if not asm:
            raise RuntimeError("Aucun objet disponible dans ce kit.")
        d = self.lib.dir(kid)
        seed = self._seed(p.get("seed"))
        res = self._blender(job, "assemble.py", {"items": asm, "output_glb": str(d / "scene.glb"),
                                                 "thumb_png": str(d / "thumb.png"), "seed": seed},
                            0.0, 1.0, "Nouvelle disposition")
        kit = self.lib.load(kid)
        kit["model"].update(triangles=res.get("triangles"), objects=res.get("objects"),
                            dimensions_m=res.get("dimensions_m"), layout=res.get("layout"),
                            created=datetime.now().isoformat(timespec="seconds"))
        self.lib.save(kit)
        return {"asset": self.public(kid)}

    # ================================================================== rig (see rigging.py)
    def job_rig(self, job: Job):
        from .rigging import rig_asset
        return rig_asset(self, job)

    def job_unload(self, job: Job):
        if self.gpu.alive():
            self.gpu.call("unload_all", {})
        return {"ok": True}
