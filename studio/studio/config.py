"""Paths, ports and presets shared by the server, the GPU worker, the CLI and the MCP server."""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------- paths
STUDIO_DIR = Path(__file__).resolve().parent.parent          # .../studio
ROOT = STUDIO_DIR.parent                                      # .../3D modeling tool
ENGINES = ROOT / "engines"
TRELLIS_ROOT = ENGINES / "trellis2"
TRELLIS_CODE = TRELLIS_ROOT / "code"
TRELLIS_PYTHON = TRELLIS_CODE / "venv" / "Scripts" / "python.exe"
BLENDER_EXE = ENGINES / "blender" / "blender.exe"
MODELS = ROOT / "models"
KLEIN_DIR = MODELS / "flux2-klein-4b"
LIBRARY = Path(os.environ.get("STUDIO3D_LIBRARY", ROOT / "library"))
WEB_DIR = STUDIO_DIR / "web"
BLENDER_SCRIPTS = STUDIO_DIR / "blender_scripts"
ANIM_LIBRARY = MODELS / "animations"
LOG_DIR = ROOT / "logs"

HOST = os.environ.get("STUDIO3D_HOST", "127.0.0.1")
PORT = int(os.environ.get("STUDIO3D_PORT", "7878"))
BASE_URL = f"http://{HOST}:{PORT}"

# ---------------------------------------------------------------- quality presets
# pipeline: TRELLIS.2 resolution ("512", "1024_cascade", "1536_cascade")
# faces: triangle budget of the master mesh, texture: size of the baked PBR maps
QUALITY_PRESETS = {
    "draft": {
        "label": "Brouillon",
        "pipeline": "512",
        "steps": 8,
        "faces": 60_000,
        "texture": 1024,
        "image_steps": 4,
        "eta": "~1 min",
    },
    "standard": {
        "label": "Standard",
        "pipeline": "1024_cascade",
        "steps": 12,
        "faces": 200_000,
        "texture": 2048,
        "image_steps": 4,
        "eta": "~3 min",
    },
    "max": {
        "label": "Qualité max",
        "pipeline": "1536_cascade",
        "steps": 16,
        "faces": 600_000,
        "texture": 4096,
        "image_steps": 6,
        "eta": "~8-15 min",
    },
}
DEFAULT_QUALITY = "standard"

# ---------------------------------------------------------------- style presets
# "image": words appended to the image prompt; the 3D model inherits the look of the reference image.
STYLE_PRESETS = {
    "auto": {
        "label": "Libre",
        "image": "",
    },
    "realistic": {
        "label": "Réaliste",
        "image": "photorealistic 3D asset, physically based materials, realistic high-resolution textures, accurate proportions",
    },
    "stylized": {
        "label": "Stylisé jeu",
        "image": "stylized 3D game asset, hand-painted textures, vibrant colors, clean readable shapes, modern stylized video game art",
    },
    "cartoon": {
        "label": "Cartoon",
        "image": "cute cartoon 3D character style, smooth rounded shapes, bold saturated colors, animated feature film look",
    },
    "anime": {
        "label": "Anime",
        "image": "anime style 3D model, cel-shaded look, clean flat colors, japanese animation aesthetic",
    },
    "lowpoly": {
        "label": "Low-poly",
        "image": "low poly 3D model, flat shaded facets, simple geometric shapes, limited color palette",
    },
    "voxel": {
        "label": "Voxel",
        "image": "voxel art 3D model made of small cubes, blocky pixel style",
    },
    "figurine": {
        "label": "Figurine",
        "image": "highly detailed collectible miniature figurine, painted resin, sculpted details, sturdy base-friendly pose",
    },
    "clay": {
        "label": "Pâte à modeler",
        "image": "claymation style, handmade plasticine look, soft matte colors",
    },
    "scifi": {
        "label": "Sci-fi",
        "image": "sci-fi hard surface design, panel lines, metallic and glowing parts, futuristic",
    },
    "fantasy": {
        "label": "Fantasy",
        "image": "high fantasy style, ornate details, magical materials, epic RPG game asset",
    },
}
DEFAULT_STYLE = "auto"

# Words always added so that the image is easy to lift into 3D (one object, whole, plain background).
IMAGE_SUFFIX_OBJECT = (
    "single isolated object, centered, the entire object fully visible and not cropped, "
    "three-quarter front view, plain pure white background, soft even studio lighting, "
    "no ground shadow, no text, high detail"
)
IMAGE_SUFFIX_SCENE = (
    "compact isometric diorama on a small square base, all elements grouped together on the base, "
    "the entire diorama fully visible and not cropped, three-quarter view from slightly above, "
    "plain pure white background, soft even studio lighting, no text, high detail"
)
IMAGE_SUFFIX_CHARACTER = (
    "single character, full body from head to feet fully visible and not cropped, standing in a neutral A-pose "
    "with arms slightly away from the body and legs slightly apart, facing the viewer, front view, "
    "plain pure white background, soft even studio lighting, no ground shadow, no text, high detail"
)

# ---------------------------------------------------------------- surface smoothing
# Feature-preserving smoothing of the final mesh (mesh_smooth.py): removes the small ripples that a glossy
# material turns into wavy, grainy-looking reflections, and keeps creases and sharp edges.
SMOOTH_LEVELS = {"none": "Aucun", "light": "Léger", "medium": "Moyen", "strong": "Fort"}
# "auto": hard-surface objects get more smoothing than organic ones, whose small relief is real detail
SMOOTH_AUTO = {"vehicle": "medium", "building": "medium", "furniture": "medium", "weapon": "medium",
               "prop": "medium"}
SMOOTH_AUTO_DEFAULT = "light"

# ---------------------------------------------------------------- export targets
EXPORT_TARGETS = {
    "glb": {"label": "GLB (universel)"},
    "unity": {"label": "Unity (FBX + GLB)"},
    "unreal": {"label": "Unreal Engine (FBX + GLB)"},
    "godot": {"label": "Godot 4 (GLB)"},
    "threejs": {"label": "Web / Three.js (GLB compressé)"},
    "print": {"label": "Impression 3D (STL + 3MF + OBJ)"},
    "obj": {"label": "OBJ + MTL"},
    "fbx": {"label": "FBX"},
    "usdz": {"label": "USDZ (AR Apple)"},
}


def ensure_dirs() -> None:
    for d in (LIBRARY, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- engine readiness
def _safetensors_complete(p: Path) -> bool:
    """True when a .safetensors file is fully downloaded (its size matches what its header announces)."""
    import json
    try:
        with open(p, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if not 0 < n < 100_000_000:
                return False
            header = json.loads(f.read(n))
        end = max((v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"), default=0)
        return p.stat().st_size == 8 + n + end
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _klein_ready() -> bool:
    import json
    d = KLEIN_DIR
    try:
        shards = set(json.loads((d / "text_encoder" / "model.safetensors.index.json").read_text())["weight_map"].values())
    except (OSError, ValueError, KeyError):
        return False
    files = [d / "text_encoder" / s for s in shards]
    files += [d / "transformer" / "diffusion_pytorch_model.safetensors", d / "vae" / "diffusion_pytorch_model.safetensors"]
    return (d / "model_index.json").exists() and all(_safetensors_complete(f) for f in files)


def _birefnet_ready() -> bool:
    d = MODELS / "birefnet"
    w = d / "model.safetensors"
    return (d / "config.json").exists() and (w.exists() and _safetensors_complete(w) or (d / "pytorch_model.bin").exists())


def _texturing_ready() -> bool:
    """Extra checkpoint of the official TRELLIS.2 texturing pipeline (retexture), fetched by setup_extras.py."""
    snaps = TRELLIS_CODE / "models" / "hub" / "models--microsoft--TRELLIS.2-4B" / "snapshots"
    for snap in snaps.glob("*"):
        w = snap / "ckpts" / "shape_enc_next_dc_f16c32_fp16.safetensors"
        if (snap / "texturing_pipeline.json").exists() and w.exists() and _safetensors_complete(w):
            return True
    return False


def engines_status() -> dict:
    return {
        "trellis": (TRELLIS_CODE / "trellis2_init_done.txt").exists(),
        "texturing": _texturing_ready(),
        "klein": _klein_ready(),
        "birefnet": _birefnet_ready(),
        "blender": BLENDER_EXE.exists(),
    }


ENGINE_LABELS = {
    "trellis": "TRELLIS.2 (image vers 3D)",
    "klein": "FLUX.2 klein (images et traduction)",
    "birefnet": "BiRefNet (détourage)",
    "texturing": "TRELLIS.2 texturage (retexturer)",
    "blender": "Blender",
}
