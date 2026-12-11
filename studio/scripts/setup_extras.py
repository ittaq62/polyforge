"""Polyforge: what the studio needs on top of the TRELLIS.2 install (run with the TRELLIS venv Python).

  * diffusers 0.37.1 (FLUX.2 klein pipeline), pinned so the venv keeps its tested huggingface-hub / transformers
  * BiRefNet (MIT) for background removal                 -> models/birefnet
  * TRELLIS.2 texturing pipeline config + shape encoder    -> Hugging Face cache of the TRELLIS install
  * FLUX.2 klein 4B (Apache 2.0) if not downloaded yet      -> models/flux2-klein-4b

Safe to run again: only what is missing is installed or downloaded.
"""
from __future__ import annotations

import importlib.metadata as md
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRELLIS_CODE = ROOT / "engines" / "trellis2" / "code"
MODELS = ROOT / "models"
os.environ.setdefault("HF_HOME", str(TRELLIS_CODE / "models"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.pop("HF_HUB_OFFLINE", None)
sys.path.insert(0, str(ROOT / "studio"))
from studio import config  # noqa: E402  (strict "fully downloaded" checks)


def step(msg):
    print(f"\n[studio] {msg}", flush=True)


def have(pkg, version=None):
    try:
        v = md.version(pkg)
    except md.PackageNotFoundError:
        return False
    return version is None or v == version


def pip(*args):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *args])


def main():
    skip_klein = "--skip-klein" in sys.argv
    step("Paquets Python")
    if not have("diffusers", "0.37.1"):
        pip("diffusers==0.37.1", "--no-deps")
    if not have("importlib_metadata"):
        pip("importlib_metadata")
    for pkg in ("fastapi", "uvicorn", "python-multipart"):
        if not have(pkg):
            pip(pkg)

    from huggingface_hub import hf_hub_download, snapshot_download

    step("BiRefNet (détourage, licence MIT)")
    bir = MODELS / "birefnet"
    if not config._birefnet_ready():
        snapshot_download("ZhengPeng7/BiRefNet", local_dir=str(bir),
                          allow_patterns=["*.py", "*.json", "model.safetensors", "README.md"])
    print("  ok:", bir)

    step("Pipeline de texture TRELLIS.2 (retexturage)")
    repo = "microsoft/TRELLIS.2-4B"
    for f in ("texturing_pipeline.json", "ckpts/shape_enc_next_dc_f16c32_fp16.json",
              "ckpts/shape_enc_next_dc_f16c32_fp16.safetensors"):
        print("  ", hf_hub_download(repo, f))
    if not config._texturing_ready():
        raise SystemExit("Le checkpoint de texture est incomplet : relance ce script.")

    step("FLUX.2 klein 4B (images de référence, licence Apache 2.0)")
    klein = MODELS / "flux2-klein-4b"
    if skip_klein:
        print("  (ignoré : --skip-klein)")
    elif not config._klein_ready():
        snapshot_download("black-forest-labs/FLUX.2-klein-4B", local_dir=str(klein),
                          allow_patterns=["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*",
                                          "transformer/*", "vae/*"])
    if not skip_klein and not config._klein_ready():
        raise SystemExit("FLUX.2 klein est incomplet : relance ce script.")
    print("  ok:", klein)
    step("Compléments installés.")


if __name__ == "__main__":
    main()
