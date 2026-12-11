"""GPU worker process.

Runs inside the TRELLIS.2 virtual environment, in a child process of the studio server, and owns every
model that needs the graphics card. Only one family of models lives in memory at a time (10 GB of VRAM,
32 GB of RAM): FLUX.2 klein (images + its Qwen3 language model) or TRELLIS.2 (3D).

Protocol: the parent puts {"id", "op", "args"} on the command queue; the worker answers on the event
queue with {"id", "type": "progress" | "log" | "result" | "error", ...}.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path


def _setup_env(trellis_code: Path) -> None:
    os.environ["TORCHDYNAMO_DISABLE"] = "1"
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    # No max_split_size_mb / garbage_collection_threshold here: transformers reserves one big block to load
    # a model and then carves the weights out of it; unsplittable blocks would load every model twice and
    # spill into (very slow) shared system memory.
    # TRELLIS.2 ships flash-attn 2.8.3; xformers (imported by diffusers) refuses to import beside anything newer
    # than 2.8.2. diffusers runs its attention with PyTorch SDPA, never through xformers' flash kernels.
    os.environ.setdefault("XFORMERS_IGNORE_FLASH_VERSION_CHECK", "1")
    os.environ.setdefault("HF_HOME", str(trellis_code / "models"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("SETUPTOOLS_USE_DISTUTILS", "stdlib")
    if str(trellis_code) not in sys.path:
        sys.path.insert(0, str(trellis_code))
    # The TRELLIS.2 Windows build looks for its helper models in ./MODELS
    os.chdir(trellis_code)


class _Cancelled(Exception):
    pass


class Worker:
    def __init__(self, emit, paths: dict):
        self.emit = emit
        self.paths = paths
        self.job_id = None
        self.family = None            # "klein" | "trellis" | "texturing" | None
        self.klein = None
        self.trellis = None
        self.texturing = None
        self.birefnet = None
        self._stage = (0.0, 1.0, "")  # progress window of the current stage

    # ------------------------------------------------------------ messaging
    def progress(self, p: float, msg: str | None = None):
        lo, hi, name = self._stage
        value = lo + (hi - lo) * max(0.0, min(1.0, p))
        self.emit({"id": self.job_id, "type": "progress", "p": value, "msg": msg or name})

    def stage(self, lo: float, hi: float, name: str):
        self._stage = (lo, hi, name)
        self.progress(0.0, name)

    def log(self, text: str):
        print(text, flush=True)
        self.emit({"id": self.job_id, "type": "log", "msg": text})

    # ------------------------------------------------------------ memory
    def _free(self, keep: str | None):
        import torch
        if keep != "klein" and self.klein is not None:
            self.log("[worker] Libération de FLUX.2 klein")
            self.klein = None
        if keep != "trellis" and self.trellis is not None:
            self.log("[worker] Libération de TRELLIS.2")
            self.trellis = None
        if keep != "texturing" and self.texturing is not None:
            self.log("[worker] Libération du pipeline de texture")
            self.texturing = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        self.family = keep

    def op_unload_all(self):
        self._free(None)
        return {"ok": True}

    # ------------------------------------------------------------ FLUX.2 klein
    # The card is shared with the desktop and the user's apps (often only 7-9 GB of the 10 GB are free) and
    # RAM can be short too, so only ONE Klein component is loaded at a time, straight from disk: the Qwen3
    # text encoder (8 GB, also our language model) or the image transformer (7.8 GB). As many of its layers
    # as fit go on the GPU, the rest stays in RAM and is streamed to the GPU when it runs (accelerate).
    # VRAM left free when a part is loaded, measured on the RTX 3080: the Qwen3 KV cache is small; the transformer
    # needs ~2.4 GB of activations (3.7 GB for an edit with a reference image) plus ~1.8 GB of allocator slack.
    # Weights that do not fit stay in RAM and cost almost nothing at 4 steps (~11 s per 1024² image either way),
    # while overfilling the card makes Windows spill into shared memory, which is several times slower.
    KLEIN_RESERVE_GB = {"te": 1.2, "transformer": 4.8}

    def _klein_state(self) -> dict:
        if self.klein is None:
            self._free("klein")
            from transformers import AutoTokenizer
            root = Path(self.paths["klein"])
            self.klein = {"part": None, "model": None, "pipe": None, "embeds": {},
                          "tok": AutoTokenizer.from_pretrained(str(root / "tokenizer")), "vae": None, "sched": None}
            self.family = "klein"
        return self.klein

    def _klein_drop_part(self):
        import torch
        k = self.klein
        if k and k["model"] is not None:
            k["model"] = None
            k["pipe"] = None
            k["part"] = None
            if k["vae"] is not None:
                # its weights sit inside the big blocks reserved while loading the transformer: on the GPU it
                # would keep ~3 GB of them from being given back
                k["vae"].to("cpu")
            gc.collect()
            torch.cuda.empty_cache()

    def _klein_max_memory(self, part: str) -> tuple:
        import torch
        free_gb = torch.cuda.mem_get_info()[0] / 2**30
        gpu_gb = max(1.0, free_gb - self.KLEIN_RESERVE_GB[part])
        return {0: f"{gpu_gb:.2f}GiB", "cpu": "64GiB"}, free_gb, gpu_gb

    def _klein_load(self, part: str):
        """Load the text encoder ("te") or the transformer ("transformer"), freeing the other one."""
        import torch
        k = self._klein_state()
        if k["part"] == part:
            return k["model"]
        self._klein_drop_part()
        root = Path(self.paths["klein"])
        max_memory, free_gb, gpu_gb = self._klein_max_memory(part)
        t0 = time.time()
        if part == "te":
            from transformers import AutoModelForCausalLM
            self.log(f"[worker] Chargement du modèle de langue Qwen3 (VRAM libre {free_gb:.1f} Go)...")
            model = AutoModelForCausalLM.from_pretrained(str(root / "text_encoder"), torch_dtype=torch.bfloat16,
                                                         device_map="auto", max_memory=max_memory,
                                                         low_cpu_mem_usage=True)
        else:
            from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline, \
                Flux2Transformer2DModel
            self.log(f"[worker] Chargement de FLUX.2 klein (VRAM libre {free_gb:.1f} Go)...")
            if k["vae"] is None:
                k["vae"] = AutoencoderKLFlux2.from_pretrained(str(root / "vae"), torch_dtype=torch.bfloat16)
                k["sched"] = FlowMatchEulerDiscreteScheduler.from_pretrained(str(root / "scheduler"))
            model = Flux2Transformer2DModel.from_pretrained(str(root / "transformer"), torch_dtype=torch.bfloat16,
                                                            device_map="auto", max_memory=max_memory,
                                                            low_cpu_mem_usage=True)
            k["vae"].to("cuda")
            pipe = Flux2KleinPipeline(scheduler=k["sched"], vae=k["vae"], text_encoder=None, tokenizer=k["tok"],
                                      transformer=model, is_distilled=True)
            pipe.set_progress_bar_config(disable=True)
            k["pipe"] = pipe
        model.eval()
        gc.collect()
        torch.cuda.empty_cache()
        k["model"], k["part"] = model, part
        on_gpu = sum(p.numel() * p.element_size() for p in model.parameters() if p.device.type == "cuda") / 2**30
        total = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**30
        self.log(f"[worker] Prêt en {time.time() - t0:.1f}s ({on_gpu:.1f} Go sur {total:.1f} Go en VRAM)")
        return model

    def _klein_embeds(self, prompt: str):
        """Prompt embeddings of FLUX.2 klein (cached, so more variants of a prompt skip the text encoder)."""
        import torch
        from diffusers import Flux2KleinPipeline
        k = self._klein_state()
        if prompt in k["embeds"]:
            return k["embeds"][prompt]
        te = self._klein_load("te")
        with torch.inference_mode():
            emb = Flux2KleinPipeline._get_qwen3_prompt_embeds(te, k["tok"], prompt, dtype=torch.bfloat16,
                                                              device=torch.device("cuda"), max_sequence_length=512,
                                                              hidden_states_layers=(9, 18, 27))
        emb = emb.cpu()
        if len(k["embeds"]) >= 24:
            k["embeds"].pop(next(iter(k["embeds"])))
        k["embeds"][prompt] = emb
        return emb

    def op_embed(self, prompts: list):
        """Prompt embeddings for several images to come (a scene kit): the text encoder is loaded once, then
        the image transformer can stay loaded for all of them."""
        self.stage(0.0, 1.0, "Lecture des prompts")
        for i, prompt in enumerate(prompts):
            self._klein_embeds(prompt)
            self.progress((i + 1) / max(1, len(prompts)))
        return {"count": len(prompts)}

    def ensure_klein(self):
        """Kept for callers that only need the tokenizer / state."""
        return self._klein_state()

    def op_llm(self, system: str, user: str, max_new_tokens: int = 600, temperature: float = 0.0):
        """Chat with the Qwen3 language model that FLUX.2 klein uses as its text encoder."""
        import torch
        k = self._klein_state()
        model, tok = self._klein_load("te"), k["tok"]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok([text], return_tensors="pt")
        inputs = {kk: v.to("cuda") for kk, v in inputs.items()}
        gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        if temperature and temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
        else:
            gen_kwargs.update(do_sample=False)
        t0 = time.time()
        with torch.inference_mode():
            out = model.generate(**inputs, **gen_kwargs)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        reply = tok.decode(new_tokens, skip_special_tokens=True).strip()
        if "</think>" in reply:
            reply = reply.split("</think>", 1)[1].strip()
        dt = time.time() - t0
        self.log(f"[worker] LLM : {len(new_tokens)} tokens en {dt:.1f}s")
        return {"text": reply}

    def op_t2i(self, prompt: str, out_paths: list, seed: int = 0, width: int = 1024, height: int = 1024,
               steps: int = 4, ref_images: list | None = None):
        """Generate len(out_paths) images (or edit ref_images when given)."""
        import torch
        from PIL import Image
        self.stage(0.0, 0.08, "Lecture du prompt")
        emb = self._klein_embeds(prompt)
        self.stage(0.08, 0.15, "Chargement du générateur d'images")
        self._klein_load("transformer")
        pipe = self.klein["pipe"]
        refs = [Image.open(p).convert("RGB") for p in (ref_images or [])]
        results = []
        n = len(out_paths)
        for i, out in enumerate(out_paths):
            s = int(seed) + i
            self.stage(0.15 + 0.85 * i / n, 0.15 + 0.85 * (i + 1) / n, f"Image {i + 1}/{n}")
            gen = torch.Generator(device="cpu").manual_seed(s)

            def _cb(_pipe, step, _t, kw):
                self.progress((step + 1) / max(1, steps), f"Image {i + 1}/{n} - étape {step + 1}/{steps}")
                return kw

            kwargs = dict(prompt_embeds=emb.to("cuda"), height=height, width=width, num_inference_steps=steps,
                          guidance_scale=1.0, generator=gen, callback_on_step_end=_cb)
            if refs:
                kwargs["image"] = refs if len(refs) > 1 else refs[0]
            with torch.inference_mode():
                img = pipe(**kwargs).images[0]
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            img.save(out)
            results.append({"path": str(out), "seed": s})
        return {"images": results}

    # ------------------------------------------------------------ background removal (BiRefNet, MIT)
    def ensure_birefnet(self):
        if self.birefnet is not None:
            return self.birefnet
        import torch
        from transformers import AutoModelForImageSegmentation
        path = self.paths["birefnet"]
        self.log("[worker] Chargement de BiRefNet (détourage)...")
        model = AutoModelForImageSegmentation.from_pretrained(path, trust_remote_code=True, local_files_only=True)
        model.eval().float()
        self.birefnet = model
        return model

    def op_rembg(self, image_path: str, out_path: str, keep_existing_alpha: bool = True):
        """Cut the object out of its background. Writes an RGBA PNG, square and centred, with a margin."""
        import numpy as np
        import torch
        from PIL import Image
        from torchvision import transforms
        img = Image.open(image_path)
        has_alpha = img.mode in ("RGBA", "LA") and np.array(img.convert("RGBA"))[:, :, 3].min() < 250
        if has_alpha and keep_existing_alpha:
            rgba = img.convert("RGBA")
        else:
            rgb = img.convert("RGB")
            model = self.ensure_birefnet()
            tf = transforms.Compose([
                transforms.Resize((1024, 1024)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            x = tf(rgb).unsqueeze(0).to("cuda")
            model.to("cuda")
            with torch.no_grad():
                pred = model(x)[-1].sigmoid().cpu()[0].squeeze()
            model.cpu()
            torch.cuda.empty_cache()
            mask = transforms.ToPILImage()(pred).resize(rgb.size, Image.Resampling.BILINEAR)
            rgba = rgb.copy()
            rgba.putalpha(mask)
        # crop to the object and pad to a square with a 7% margin
        a = np.array(rgba)[:, :, 3]
        ys, xs = np.where(a > 20)
        if len(xs) == 0:
            raise RuntimeError("Aucun objet détecté dans l'image (le détourage a tout retiré).")
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        crop = rgba.crop((x0, y0, x1 + 1, y1 + 1))
        side = int(max(crop.size) * 1.14)
        canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        canvas.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
        if side > 1024:
            canvas = canvas.resize((1024, 1024), Image.Resampling.LANCZOS)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path)
        coverage = float((a > 20).mean())
        return {"path": str(out_path), "bbox": [int(x0), int(y0), int(x1), int(y1)], "coverage": coverage}

    # ------------------------------------------------------------ TRELLIS.2
    def _patch_progress(self):
        """Route the tqdm loops of the TRELLIS samplers into our progress reports."""
        import importlib
        import pkgutil
        import trellis2.pipelines.samplers as samplers_pkg
        worker = self

        class _ReportingTqdm:
            def __init__(self, iterable=None, total=None, desc=None, disable=False, **kw):
                self.iterable = iterable
                self.total = total if total is not None else (len(iterable) if iterable is not None and hasattr(iterable, "__len__") else None)
                self.n = 0

            def __iter__(self):
                for item in self.iterable:
                    yield item
                    self.n += 1
                    if self.total:
                        worker.progress(self.n / self.total)

            def update(self, k=1):
                self.n += k
                if self.total:
                    worker.progress(self.n / self.total)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def close(self):
                pass

            def set_description(self, *a, **k):
                pass

            def set_postfix(self, *a, **k):
                pass

        for mod_info in pkgutil.iter_modules(samplers_pkg.__path__):
            mod = importlib.import_module(f"trellis2.pipelines.samplers.{mod_info.name}")
            if hasattr(mod, "tqdm"):
                mod.tqdm = _ReportingTqdm

    def _wrap_stages(self, pipeline, pipeline_type: str):
        """Give each sampling stage its own slice of the progress bar."""
        if getattr(pipeline, "_studio_wrapped", False):
            pipeline._studio_stage_plan = pipeline_type
            return
        worker = self
        plans = {
            "512": [(0.00, 0.25, "Structure 3D"), (0.25, 0.55, "Forme"), (0.55, 0.85, "Matériaux PBR")],
            "cascade": [(0.00, 0.20, "Structure 3D"), (0.20, 0.38, "Forme (basse résolution)"),
                        (0.38, 0.62, "Forme (haute résolution)"), (0.62, 0.85, "Matériaux PBR")],
        }
        orig_ss = pipeline.sample_sparse_structure
        orig_shape = pipeline.sample_shape_slat
        orig_tex = pipeline.sample_tex_slat
        state = {"i": 0}

        def plan():
            return plans["512" if pipeline._studio_stage_plan == "512" else "cascade"]

        def enter():
            p = plan()
            i = min(state["i"], len(p) - 1)
            worker.stage(*p[i])
            state["i"] += 1

        def ss(*a, **k):
            state["i"] = 0
            enter()
            return orig_ss(*a, **k)

        def shape(*a, **k):
            enter()
            return orig_shape(*a, **k)

        def tex(*a, **k):
            p = plan()
            state["i"] = len(p) - 1
            enter()
            return orig_tex(*a, **k)

        pipeline.sample_sparse_structure = ss
        pipeline.sample_shape_slat = shape
        pipeline.sample_tex_slat = tex
        pipeline._studio_wrapped = True
        pipeline._studio_stage_plan = pipeline_type

    def _apply_fork_patches(self):
        try:
            from pipeline_worker import _apply_patches  # shipped with the TRELLIS.2 Windows build
            _apply_patches()
        except Exception as e:  # pragma: no cover - only informative
            self.log(f"[worker] Patchs Windows de TRELLIS.2 non appliqués: {e}")

    def _replace_trellis_rembg(self):
        """TRELLIS.2 would load RMBG-2.0 (non-commercial licence) for its own background removal. The studio
        always cuts the object out with BiRefNet (MIT) before TRELLIS, so this stand-in never loads RMBG and,
        if TRELLIS ever gets an opaque image, delegates to our BiRefNet."""
        import trellis2.pipelines.rembg as trellis_rembg
        worker = self

        class StudioRembg:
            def __init__(self, *a, **k):
                pass

            def to(self, *a, **k):
                pass

            def cuda(self):
                pass

            def cpu(self):
                pass

            def __call__(self, image):
                import tempfile
                from PIL import Image
                with tempfile.TemporaryDirectory() as tmp:
                    src, dst = Path(tmp) / "in.png", Path(tmp) / "out.png"
                    image.save(src)
                    worker.op_rembg(str(src), str(dst), keep_existing_alpha=False)
                    return Image.open(dst).convert("RGBA").copy()

        trellis_rembg.BiRefNet = StudioRembg  # the class name pipeline.json asks for

    def _lazy_trellis_loader(self):
        """Pipeline.from_pretrained of TRELLIS.2, but each network is read from disk when first used."""
        from huggingface_hub import hf_hub_download
        from trellis2.pipelines.base import Pipeline
        from studio.trellis_texturing import LazyModels
        worker = self

        def from_pretrained(path: str):
            local = Path(path) / "pipeline.json"
            cfg = str(local) if local.exists() else hf_hub_download(path, "pipeline.json")
            with open(cfg, "r", encoding="utf-8") as f:
                args = json.load(f)["args"]
            pipe = Pipeline(LazyModels(path, args["models"], worker.log))
            pipe._pretrained_args = args
            return pipe

        return Pipeline, from_pretrained

    def ensure_trellis(self):
        if self.trellis is not None:
            return self.trellis
        self._free("trellis")
        import torch
        self._apply_fork_patches()
        self._replace_trellis_rembg()
        from trellis2.pipelines import Trellis2ImageTo3DPipeline
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA indisponible : vérifie les pilotes NVIDIA.")
        t0 = time.time()
        self.log("[worker] Chargement de TRELLIS.2 4B...")
        base_pipeline, lazy_from_pretrained = self._lazy_trellis_loader()
        original = base_pipeline.__dict__["from_pretrained"]
        base_pipeline.from_pretrained = staticmethod(lazy_from_pretrained)
        try:
            pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
        finally:
            base_pipeline.from_pretrained = original
        pipe.models.on_load = pipe._convert_bf16_to_fp16_if_needed  # what TRELLIS does to its models in cuda()
        pipe.cuda()
        self._patch_progress()
        self.trellis = pipe
        self.family = "trellis"
        self.log(f"[worker] TRELLIS.2 prêt en {time.time() - t0:.1f}s")
        return pipe

    def _sampler_params(self, steps: int | None, base: dict, overrides: dict | None):
        p = {}
        if steps:
            p["steps"] = int(steps)
        if overrides:
            p.update(overrides)
        return p

    def op_i23d(self, image_path: str, out_glb: str, out_latent: str, seed: int = 0,
                pipeline_type: str = "1024_cascade", steps: int | None = None, faces: int = 200_000,
                texture: int = 2048, ss_params: dict | None = None, shape_params: dict | None = None,
                tex_params: dict | None = None, max_num_tokens: int = 49152, smooth: str = "none"):
        import numpy as np
        import torch
        from PIL import Image
        pipe = self.ensure_trellis()
        self._wrap_stages(pipe, pipeline_type)
        img = Image.open(image_path)
        t0 = time.time()
        self.stage(0.0, 0.02, "Préparation de l'image")
        with torch.inference_mode():
            prepared = pipe.preprocess_image(img)
            shape_slat, tex_slat, res = pipe.run(
                prepared,
                seed=int(seed),
                preprocess_image=False,
                sparse_structure_sampler_params=self._sampler_params(steps, {}, ss_params),
                shape_slat_sampler_params=self._sampler_params(steps, {}, shape_params),
                tex_slat_sampler_params=self._sampler_params(steps, {}, tex_params),
                pipeline_type=pipeline_type,
                return_before_decode=True,
                max_num_tokens=max_num_tokens,
            )
        gen_time = time.time() - t0
        Path(out_latent).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_latent,
            shape_feats=shape_slat.feats.float().cpu().numpy(),
            tex_feats=tex_slat.feats.float().cpu().numpy(),
            coords=shape_slat.coords.cpu().numpy(),
            res=np.array([res]),
            dtype=np.array([str(shape_slat.feats.dtype).replace("torch.", "")]),
        )
        del shape_slat, tex_slat
        torch.cuda.empty_cache()
        info = self.op_extract(out_latent, out_glb, faces=faces, texture=texture, smooth=smooth, _lo=0.85)
        info["generation_seconds"] = round(gen_time, 1)
        info["resolution"] = int(res)
        return info

    def op_extract(self, latent_path: str, out_glb: str, faces: int = 200_000, texture: int = 2048,
                   smooth: str = "none", _lo: float = 0.0):
        """Latents -> textured mesh -> GLB (remesh, decimation, UV unwrap, PBR baking, surface smoothing)."""
        import numpy as np
        import torch
        import o_voxel
        from trellis2.modules.sparse import SparseTensor
        pipe = self.ensure_trellis()
        data = np.load(latent_path)
        res = int(data["res"][0])
        self.stage(_lo, _lo + (1 - _lo) * 0.35, "Décodage du maillage")
        dtype = getattr(torch, str(data["dtype"][0])) if "dtype" in data.files else torch.float32
        with torch.inference_mode():
            shape_slat = SparseTensor(
                feats=torch.from_numpy(data["shape_feats"]).to(dtype).cuda(),
                coords=torch.from_numpy(data["coords"]).cuda(),
            )
            tex_slat = shape_slat.replace(torch.from_numpy(data["tex_feats"]).to(dtype).cuda())
            mesh = pipe.decode_latent(shape_slat, tex_slat, res)[0]
            mesh.attrs = mesh.attrs.float()
            del shape_slat, tex_slat
            for _, model in pipe.models.items():
                model.cpu()
            torch.cuda.empty_cache()
            self.stage(_lo + (1 - _lo) * 0.35, 0.99, "Retopologie, UV et cuisson des textures PBR")
            src_faces = int(mesh.faces.shape[0])
            glb = o_voxel.postprocess.to_glb(
                vertices=mesh.vertices,
                faces=mesh.faces,
                attr_volume=mesh.attrs,
                coords=mesh.coords,
                attr_layout=pipe.pbr_attr_layout,
                grid_size=res,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                decimation_target=int(faces),
                texture_size=int(texture),
                remesh=True,
                remesh_band=1,
                remesh_project=0,
                use_tqdm=False,
            )
            if smooth and smooth != "none":
                # only the vertex positions move (a few millimetres): UVs and baked textures stay valid
                import trimesh
                from studio.mesh_smooth import smooth_surface
                t_s = time.time()
                new_v, new_n = smooth_surface(np.asarray(glb.vertices), np.asarray(glb.faces), smooth)
                if new_n is not None:
                    glb = trimesh.Trimesh(vertices=new_v, faces=glb.faces, vertex_normals=new_n,
                                          visual=glb.visual, process=False)
                    self.log(f"[worker] Surface lissée ({smooth}) en {time.time() - t_s:.1f} s")
            Path(out_glb).parent.mkdir(parents=True, exist_ok=True)
            glb.export(out_glb)
            n_faces = int(len(glb.faces)) if hasattr(glb, "faces") else None
            del mesh, glb
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        return {"glb": str(out_glb), "faces": n_faces, "source_faces": src_faces, "texture": int(texture)}

    # ------------------------------------------------------------ TRELLIS.2 texturing (retexture)
    def ensure_texturing(self):
        if self.texturing is not None:
            return self.texturing
        self._free("texturing")
        self._apply_fork_patches()
        from studio.trellis_texturing import load_texturing_pipeline
        t0 = time.time()
        self.log("[worker] Chargement du pipeline de texture TRELLIS.2...")
        pipe = load_texturing_pipeline(log=self.log)
        self._patch_progress()
        self.texturing = pipe
        self.family = "texturing"
        self.log(f"[worker] Pipeline de texture prêt en {time.time() - t0:.1f}s")
        return pipe

    def op_texture(self, mesh_path: str, image_path: str, out_glb: str, seed: int = 0,
                   resolution: int = 1024, texture: int = 2048, steps: int | None = None):
        import torch
        import trimesh
        from PIL import Image
        pipe = self.ensure_texturing()
        mesh = trimesh.load(mesh_path, force="mesh", process=False)
        img = Image.open(image_path)
        self.stage(0.0, 0.9, "Génération des matériaux PBR")
        params = {"steps": int(steps)} if steps else {}
        with torch.inference_mode():
            out = pipe.run(mesh, img, seed=int(seed), tex_slat_sampler_params=params,
                           resolution=int(resolution), texture_size=int(texture))
        self.stage(0.9, 1.0, "Export")
        Path(out_glb).parent.mkdir(parents=True, exist_ok=True)
        out.export(out_glb)
        torch.cuda.empty_cache()
        return {"glb": str(out_glb)}

    # ------------------------------------------------------------ misc
    def op_status(self):
        import torch
        info = {"family": self.family, "cuda": torch.cuda.is_available()}
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            info.update(gpu=torch.cuda.get_device_name(0), vram_free_mb=free // 2**20, vram_total_mb=total // 2**20)
        return info


def worker_main(cmd_q, evt_q, paths: dict):
    trellis_code = Path(paths["trellis_code"])
    _setup_env(trellis_code)
    studio_dir = paths.get("studio_dir")
    if studio_dir and studio_dir not in sys.path:
        sys.path.insert(0, studio_dir)

    def emit(msg):
        evt_q.put(msg)

    try:
        import torch  # noqa: F401  (fail fast if the environment is broken)
        worker = Worker(emit, paths)
        emit({"id": None, "type": "ready", "info": worker.op_status()})
    except Exception as e:
        traceback.print_exc()
        emit({"id": None, "type": "fatal", "error": f"{type(e).__name__}: {e}"})
        return

    while True:
        cmd = cmd_q.get()
        if cmd is None or cmd.get("op") == "shutdown":
            break
        worker.job_id = cmd.get("id")
        worker._stage = (0.0, 1.0, "")
        op = getattr(worker, "op_" + cmd["op"], None)
        try:
            if op is None:
                raise ValueError(f"Opération inconnue : {cmd['op']}")
            result = op(**(cmd.get("args") or {}))
            emit({"id": worker.job_id, "type": "result", "result": result})
        except Exception as e:
            tb = traceback.format_exc()
            print(tb, flush=True)
            msg = f"{type(e).__name__}: {e}"
            if "out of memory" in str(e).lower():
                msg = ("Mémoire vidéo insuffisante (VRAM). Ferme les autres programmes qui utilisent la carte "
                       "graphique ou choisis une qualité plus basse. Détail : " + msg)
            emit({"id": worker.job_id, "type": "error", "error": msg, "traceback": tb[-4000:]})
            try:
                import torch
                gc.collect()
                torch.cuda.empty_cache()
            except Exception:
                pass
        finally:
            worker.job_id = None
