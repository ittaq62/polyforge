"""TRELLIS.2 texturing pipeline (new PBR materials for an existing mesh, guided by an image).

Adapted from microsoft/TRELLIS.2, trellis2/pipelines/trellis2_texturing.py (MIT License,
Copyright (c) Microsoft Corporation), for the Windows fork installed in engines/trellis2:
  * loaded from texturing_pipeline.json of microsoft/TRELLIS.2-4B, in the local Hugging Face cache;
  * no background-removal model: the studio always gives an RGBA image already cut out (BiRefNet);
  * low-VRAM mode: each model goes to the GPU only for its own stage;
  * each network is read from disk the first time it is used (LazyModels, also used for image -> 3D).
Runs inside the GPU worker (TRELLIS venv, cwd = engines/trellis2/code).
"""
from __future__ import annotations

import contextlib
import json
from typing import Callable

import cv2
import numpy as np
import torch
import torch.nn as nn
import trimesh
from PIL import Image

REPO = "microsoft/TRELLIS.2-4B"
CONFIG = "texturing_pipeline.json"


@contextlib.contextmanager
def _no_weight_init():
    """Turn torch.nn.init into no-ops while a model is created (its weights come from a checkpoint)."""
    import torch.nn.init as init
    names = ["uniform_", "normal_", "trunc_normal_", "constant_", "zeros_", "ones_", "eye_", "dirac_",
             "xavier_uniform_", "xavier_normal_", "kaiming_uniform_", "kaiming_normal_", "orthogonal_", "sparse_"]
    saved = {n: getattr(init, n) for n in names if hasattr(init, n)}

    def skip(tensor, *args, **kwargs):
        return tensor

    for n in saved:
        setattr(init, n, skip)
    try:
        yield
    finally:
        for n, fn in saved.items():
            setattr(init, n, fn)


class _LargeOnMeta(torch.overrides.TorchFunctionMode):
    """Tensors of at least `min_numel` elements created by torch.empty/zeros/ones/rand/randn/full without an
    explicit device go to the meta device (no memory); smaller ones are created for real. The weights of a
    network are large and come from its checkpoint; what a network computes at construction (rotary
    frequencies...) is small and stays exact."""

    FACTORIES = {torch.empty, torch.zeros, torch.ones, torch.rand, torch.randn, torch.full}

    def __init__(self, min_numel: int = 1 << 20):
        super().__init__()
        self.min_numel = min_numel

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if func in self.FACTORIES and kwargs.get("device") is None and args:
            size = args[0] if isinstance(args[0], (tuple, list, torch.Size)) else                 (args if func is not torch.full else ())
            try:
                n = 1
                for d in size:
                    n *= int(d)
            except (TypeError, ValueError):
                n = 0
            if size and n >= self.min_numel:
                kwargs["device"] = "meta"
        return func(*args, **kwargs)


class LazyModels(dict):
    """The models of a TRELLIS.2 pipeline, read from disk the first time each one is used.

    TRELLIS.2 reads all of its networks (about 15 GB) into RAM up front, although one generation only uses the
    512 or the 1024 ones. Items, values and len only see the networks already read; `in` sees them all.
    Networks stay in RAM for the next generation, unless free RAM runs short: then the least recently used
    ones are dropped before a new one is read (they are read again from disk when needed)."""

    RAM_MARGIN = 3 * 2**30  # RAM left to Windows and the other programs when a network is read

    def __init__(self, repo: str, specs: dict, log: Callable | None = None):
        super().__init__()
        self.repo, self.specs, self.log, self.on_load = repo, dict(specs), log, None
        self._used, self._clock = {}, 0

    def __contains__(self, key):
        return key in self.specs or dict.__contains__(self, key)

    def __getitem__(self, key):
        model = dict.__getitem__(self, key)  # __missing__ reads it from disk
        self._clock += 1
        self._used[key] = self._clock
        return model

    @staticmethod
    def _files(path: str) -> tuple[str, str]:
        """Config and weights of a checkpoint path, as trellis2.models.from_pretrained finds them."""
        import os
        from huggingface_hub import hf_hub_download
        if os.path.exists(f"{path}.json") and os.path.exists(f"{path}.safetensors"):
            return f"{path}.json", f"{path}.safetensors"
        parts = path.split("/")
        repo_id, name = "/".join(parts[:2]), "/".join(parts[2:])
        return hf_hub_download(repo_id, f"{name}.json"), hf_hub_download(repo_id, f"{name}.safetensors")

    @staticmethod
    def _meta_leftovers(model) -> bool:
        for m in model.modules():
            for v in vars(m).values():
                if isinstance(v, torch.Tensor) and v.is_meta:
                    return True
        return False

    @staticmethod
    def _build(config_file: str, weights_file: str, mode: str):
        """Like trellis2.models.from_pretrained.

        mode "meta": the large tensors are laid out without memory, then given storage in their final precision
        and filled from the checkpoint; this avoids a float32 copy of a 1.3B network (5 GB) and its random
        initialisation (17 s). It is used only when the checkpoint holds every large tensor and no large
        tensor attribute was computed at construction; otherwise None is returned.
        mode "skip": normal construction without the random initialisation. mode "full": as TRELLIS does."""
        from safetensors.torch import load_file
        from trellis2 import models
        with open(config_file, "r", encoding="utf-8") as f:
            config = json.load(f)
        cls = getattr(models, config["name"])
        state = load_file(weights_file)
        if mode == "meta":
            try:
                with _no_weight_init(), _LargeOnMeta():
                    model = cls(**config["args"])
            except Exception:
                return None, None
            named = list(model.named_parameters()) + list(model.named_buffers())
            if any(t.is_meta and n not in state for n, t in named) or LazyModels._meta_leftovers(model):
                return None, None
            for m in model.modules():  # storage for the large tensors, filled by load_state_dict below
                for name, t in list(m._parameters.items()):
                    if t is not None and t.is_meta:
                        m._parameters[name] = torch.nn.Parameter(torch.empty_like(t, device="cpu"),
                                                                 requires_grad=t.requires_grad)
                for name, t in list(m._buffers.items()):
                    if t is not None and t.is_meta:
                        m._buffers[name] = torch.empty_like(t, device="cpu")
        else:
            with (_no_weight_init() if mode == "skip" else contextlib.nullcontext()):
                model = cls(**config["args"])
        result = model.load_state_dict(state, strict=False)
        # a missing buffer (rope_phases...) is computed at construction; a missing parameter would be random
        params = {n for n, _ in model.named_parameters()}
        return model, [k for k in result.missing_keys if k in params]

    def _make_room(self, need: int, keep: str):
        try:
            import psutil
        except ImportError:
            return
        import gc
        while psutil.virtual_memory().available < need + self.RAM_MARGIN:
            loaded = [k for k in dict.keys(self) if k != keep]
            if not loaded:
                return
            victim = min(loaded, key=lambda k: self._used.get(k, 0))
            dict.pop(self, victim)
            self._used.pop(victim, None)
            gc.collect()
            if self.log:
                self.log(f"[worker] Réseau {victim} libéré de la RAM (mémoire presque pleine)")

    def __missing__(self, key):
        if key not in self.specs:
            raise KeyError(key)
        import os
        import time
        t0 = time.time()
        spec = self.specs[key]
        # the first use is often inside a sampler's inference_mode: build the weights as normal tensors
        with torch.inference_mode(False):
            try:
                files = self._files(f"{self.repo}/{spec}")
            except Exception:
                files = self._files(spec)
            self._make_room(int(os.path.getsize(files[1]) * 1.3), key)
            model, missing = self._build(*files, mode="meta")
            if model is None:
                model, missing = self._build(*files, mode="skip")
            if missing:  # a parameter the checkpoint lacks must keep its initial value: build it the normal way
                model, _ = self._build(*files, mode="full")
            model.eval()
            dict.__setitem__(self, key, model)
            if self.on_load is not None:
                self.on_load()
        if self.log:
            self.log(f"[worker] Réseau {key} chargé en {time.time() - t0:.1f}s")
        return model


def load_texturing_pipeline(repo: str = REPO, low_vram: bool = True, log: Callable | None = None) -> "Trellis2TexturingPipeline":
    from huggingface_hub import hf_hub_download
    from trellis2.modules import image_feature_extractor
    from trellis2.pipelines import samplers

    with open(hf_hub_download(repo, CONFIG), "r", encoding="utf-8") as f:
        args = json.load(f)["args"]
    loaded = LazyModels(repo, args["models"], log)
    sampler = getattr(samplers, args["tex_slat_sampler"]["name"])(**args["tex_slat_sampler"]["args"])
    cond_model = getattr(image_feature_extractor, args["image_cond_model"]["name"])(**args["image_cond_model"]["args"])
    pipe = Trellis2TexturingPipeline(
        models=loaded,
        tex_slat_sampler=sampler,
        tex_slat_sampler_params=args["tex_slat_sampler"]["params"],
        shape_slat_normalization=args["shape_slat_normalization"],
        tex_slat_normalization=args["tex_slat_normalization"],
        image_cond_model=cond_model,
        low_vram=low_vram,
    )
    pipe.to(torch.device("cuda"))
    return pipe


class Trellis2TexturingPipeline:
    pbr_attr_layout = {
        "base_color": slice(0, 3),
        "metallic": slice(3, 4),
        "roughness": slice(4, 5),
        "alpha": slice(5, 6),
    }

    def __init__(self, models: dict[str, nn.Module], tex_slat_sampler, tex_slat_sampler_params: dict,
                 shape_slat_normalization: dict, tex_slat_normalization: dict, image_cond_model: Callable,
                 low_vram: bool = True):
        self.models = models
        for m in self.models.values():
            m.eval()
        self.tex_slat_sampler = tex_slat_sampler
        self.tex_slat_sampler_params = tex_slat_sampler_params
        self.shape_slat_normalization = shape_slat_normalization
        self.tex_slat_normalization = tex_slat_normalization
        self.image_cond_model = image_cond_model
        self.low_vram = low_vram
        self.device = torch.device("cpu")

    def to(self, device: torch.device) -> None:
        self.device = device
        if not self.low_vram:
            for m in self.models.values():
                m.to(device)
            self.image_cond_model.to(device)

    def cpu(self) -> None:
        for m in self.models.values():
            m.cpu()
        self.image_cond_model.cpu()

    # ------------------------------------------------------------------ inputs
    @staticmethod
    def preprocess_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        """Unit cube, glTF Y-up -> TRELLIS Z-up."""
        vertices = np.asarray(mesh.vertices, dtype=np.float64).copy()
        vmin, vmax = vertices.min(axis=0), vertices.max(axis=0)
        center = (vmin + vmax) / 2
        scale = 0.99999 / (vmax - vmin).max()
        vertices = (vertices - center) * scale
        tmp = vertices[:, 1].copy()
        vertices[:, 1] = -vertices[:, 2]
        vertices[:, 2] = tmp
        vertices = np.clip(vertices, -0.5, 0.5)
        return trimesh.Trimesh(vertices=vertices, faces=np.asarray(mesh.faces), process=False)

    @staticmethod
    def preprocess_image(image: Image.Image) -> Image.Image:
        """Crop to the object (alpha) and premultiply on black, like the original pipeline."""
        if image.mode != "RGBA":
            image = image.convert("RGBA")
        scale = min(1, 1024 / max(image.size))
        if scale < 1:
            image = image.resize((int(image.width * scale), int(image.height * scale)), Image.Resampling.LANCZOS)
        arr = np.array(image)
        alpha = arr[:, :, 3]
        pts = np.argwhere(alpha > 0.8 * 255)
        if len(pts) == 0:
            pts = np.argwhere(alpha > 0)
        if len(pts) == 0:
            raise RuntimeError("Image de référence vide après détourage.")
        x0, y0, x1, y1 = pts[:, 1].min(), pts[:, 0].min(), pts[:, 1].max(), pts[:, 0].max()
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        size = max(x1 - x0, y1 - y0)
        image = image.crop((cx - size // 2, cy - size // 2, cx + size // 2, cy + size // 2))
        out = np.array(image).astype(np.float32) / 255
        out = out[:, :, :3] * out[:, :, 3:4]
        return Image.fromarray((out * 255).astype(np.uint8))

    def get_cond(self, image: list, resolution: int) -> dict:
        self.image_cond_model.image_size = resolution
        if self.low_vram:
            self.image_cond_model.to(self.device)
        cond = self.image_cond_model(image)
        if self.low_vram:
            self.image_cond_model.cpu()
        return {"cond": cond, "neg_cond": torch.zeros_like(cond)}

    # ------------------------------------------------------------------ latents
    def encode_shape_slat(self, mesh: trimesh.Trimesh, resolution: int = 1024):
        import o_voxel
        from trellis2.modules.sparse import SparseTensor

        vertices = torch.from_numpy(mesh.vertices).float()
        faces = torch.from_numpy(mesh.faces).long()
        voxel_indices, dual_vertices, intersected = o_voxel.convert.mesh_to_flexible_dual_grid(
            vertices.cpu(), faces.cpu(),
            grid_size=resolution,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            face_weight=1.0,
            boundary_weight=0.2,
            regularization_weight=1e-2,
            timing=False,
        )
        vertices = SparseTensor(
            feats=dual_vertices * resolution - voxel_indices,
            coords=torch.cat([torch.zeros_like(voxel_indices[:, 0:1]), voxel_indices], dim=-1),
        ).to(self.device)
        # The fork's sparse convolution, on large grids (1024), empties x.feats before reading x.shape: the
        # shape has to be known by then, or it comes out without its channel dimension.
        _ = vertices.shape
        intersected = vertices.replace(intersected).to(self.device)
        _ = intersected.shape
        enc = self.models["shape_slat_encoder"]
        if self.low_vram:
            enc.to(self.device)
        shape_slat = enc(vertices, intersected)
        if self.low_vram:
            enc.cpu()
        return shape_slat

    def sample_tex_slat(self, cond: dict, flow_model, shape_slat, sampler_params: dict):
        std = torch.tensor(self.shape_slat_normalization["std"])[None].to(shape_slat.device)
        mean = torch.tensor(self.shape_slat_normalization["mean"])[None].to(shape_slat.device)
        shape_slat = (shape_slat - mean) / std
        in_channels = flow_model.in_channels if isinstance(flow_model, nn.Module) else flow_model[0].in_channels
        noise = shape_slat.replace(
            feats=torch.randn(shape_slat.coords.shape[0], in_channels - shape_slat.feats.shape[1]).to(self.device))
        params = {**self.tex_slat_sampler_params, **sampler_params}
        if self.low_vram:
            flow_model.to(self.device)
        slat = self.tex_slat_sampler.sample(flow_model, noise, concat_cond=shape_slat, **cond, **params,
                                            verbose=True, tqdm_desc="Sampling texture SLat").samples
        if self.low_vram:
            flow_model.cpu()
        std = torch.tensor(self.tex_slat_normalization["std"])[None].to(slat.device)
        mean = torch.tensor(self.tex_slat_normalization["mean"])[None].to(slat.device)
        return slat * std + mean

    def decode_tex_slat(self, slat):
        """The texture decoder upsamples with the voxel subdivisions the shape encoder left in the latent's
        spatial cache. The Windows fork's decoder empties that cache after each level to save VRAM (its own
        image pipeline passes guide_subs instead), so a copy of it is put back before each upsampling block."""
        from trellis2.models.sc_vaes import sparse_unet_vae
        dec = self.models["tex_slat_decoder"]
        saved = dict(slat._spatial_cache)
        block_cls = sparse_unet_vae.SparseResBlockC2S3d
        original = block_cls.forward

        def forward(block, x, subdiv=None):
            if subdiv is None and x.get_spatial_cache(f"channel2spatial_{block.updown.factor}") is None:
                x._spatial_cache = dict(saved)  # a copy: the decoder clears the dict it is given
            return original(block, x, subdiv)

        if self.low_vram:
            dec.to(self.device)
        block_cls.forward = forward
        try:
            ret = dec(slat) * 0.5 + 0.5
        finally:
            block_cls.forward = original
        if self.low_vram:
            dec.cpu()
        return ret

    # ------------------------------------------------------------------ output
    def postprocess_mesh(self, mesh: trimesh.Trimesh, pbr_voxel, resolution: int = 1024,
                         texture_size: int = 1024) -> trimesh.Trimesh:
        import cumesh
        import flex_gemm
        import nvdiffrast.torch as dr

        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.faces)
        normals = np.asarray(mesh.vertex_normals)
        vertices_t = torch.from_numpy(vertices).float().cuda()
        faces_t = torch.from_numpy(faces).int().cuda()
        cm = cumesh.CuMesh()
        cm.init(vertices_t, faces_t)
        vertices_t, faces_t, uvs_t, vmap = cm.uv_unwrap(return_vmaps=True)
        vertices_t, faces_t, uvs_t = vertices_t.cuda(), faces_t.cuda(), uvs_t.cuda()
        vertices = vertices_t.cpu().numpy()
        faces = faces_t.cpu().numpy()
        uvs = uvs_t.cpu().numpy()
        normals = normals[vmap.cpu().numpy()]

        ctx = dr.RasterizeCudaContext()
        uv4 = torch.cat([uvs_t * 2 - 1, torch.zeros_like(uvs_t[:, :1]), torch.ones_like(uvs_t[:, :1])], dim=-1)
        rast, _ = dr.rasterize(ctx, uv4.unsqueeze(0), faces_t, resolution=[texture_size, texture_size])
        mask = rast[0, ..., 3] > 0
        pos = dr.interpolate(vertices_t.unsqueeze(0), rast, faces_t)[0][0]
        attrs = torch.zeros(texture_size, texture_size, pbr_voxel.shape[1], device=self.device)
        attrs[mask] = flex_gemm.ops.grid_sample.grid_sample_3d(
            pbr_voxel.feats.float(), pbr_voxel.coords,
            shape=torch.Size([*pbr_voxel.shape, *pbr_voxel.spatial_shape]),
            grid=((pos[mask] + 0.5) * resolution).reshape(1, -1, 3),
            mode="trilinear",
        )
        mask = mask.cpu().numpy()
        L = self.pbr_attr_layout

        def chan(sl):
            return np.clip(attrs[..., sl].cpu().numpy() * 255, 0, 255).astype(np.uint8)

        base_color, metallic, roughness, alpha = chan(L["base_color"]), chan(L["metallic"]), chan(L["roughness"]), chan(L["alpha"])
        inv = (~mask).astype(np.uint8)
        base_color = cv2.inpaint(base_color, inv, 3, cv2.INPAINT_TELEA)
        metallic = cv2.inpaint(metallic, inv, 1, cv2.INPAINT_TELEA)[..., None]
        roughness = cv2.inpaint(roughness, inv, 1, cv2.INPAINT_TELEA)[..., None]
        alpha = cv2.inpaint(alpha, inv, 1, cv2.INPAINT_TELEA)[..., None]
        material = trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.fromarray(np.concatenate([base_color, alpha], axis=-1)),
            baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
            metallicRoughnessTexture=Image.fromarray(np.concatenate([np.zeros_like(metallic), roughness, metallic], axis=-1)),
            metallicFactor=1.0,
            roughnessFactor=1.0,
            alphaMode="OPAQUE",
            doubleSided=True,
        )
        # back to glTF Y-up
        vertices = vertices.copy()
        normals = normals.copy()
        vertices[:, 1], vertices[:, 2] = vertices[:, 2], -vertices[:, 1].copy()
        normals[:, 1], normals[:, 2] = normals[:, 2], -normals[:, 1].copy()
        uvs = uvs.copy()
        uvs[:, 1] = 1 - uvs[:, 1]
        return trimesh.Trimesh(vertices=vertices, faces=faces, vertex_normals=normals, process=False,
                               visual=trimesh.visual.TextureVisuals(uv=uvs, material=material))

    @torch.no_grad()
    def run(self, mesh: trimesh.Trimesh, image: Image.Image, seed: int = 42, tex_slat_sampler_params: dict | None = None,
            preprocess_image: bool = True, resolution: int = 1024, texture_size: int = 2048) -> trimesh.Trimesh:
        if preprocess_image:
            image = self.preprocess_image(image)
        mesh = self.preprocess_mesh(mesh)
        torch.manual_seed(seed)
        cond = self.get_cond([image], 512 if resolution == 512 else 1024)
        shape_slat = self.encode_shape_slat(mesh, resolution)
        flow = self.models["tex_slat_flow_model_512" if resolution == 512 else "tex_slat_flow_model_1024"]
        tex_slat = self.sample_tex_slat(cond, flow, shape_slat, tex_slat_sampler_params or {})
        pbr_voxel = self.decode_tex_slat(tex_slat)
        return self.postprocess_mesh(mesh, pbr_voxel, resolution, texture_size)
