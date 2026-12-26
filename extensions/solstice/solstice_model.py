"""Solstice-62M (32x32 RGBA pixel art) as an ai-toolkit architecture: `model.arch: "solstice"`.

Solstice works directly in pixel space (no VAE): a sprite is 4 channels, RGB in [-1, 1] (0 under transparency) and a
binary alpha at -1 / +1. The text encoder is T5Gemma-2b (64 tokens, padding zeroed, plus a masked-mean pool), the
teacher predicts x0 and returns the rectified-flow velocity eps - x0, and it is self-conditioned on its previous x0
estimate. Everything model-specific comes from the Solstice repository itself (model.py, generate.py,
solstice_metadata.py and train_lora.py are imported from it), so this file only maps ai-toolkit's hooks onto the
reference trainer, train_lora.py:

  ai-toolkit hook                    what it does here (train_lora.py equivalent)
  encode_images / decode_latents     RGBA tensor -> the model's 4 channels (to_x0); no VAE
  get_prompt_embeds                  "pixel art, 32px, <trigger>, <caption>" through T5Gemma (Texts), "" unprefixed;
                                     also the left/right-mirrored caption for flip training (mirror_text)
  inject_trigger_into_prompt         "<trigger>, <caption>" (with_trigger); a dropped caption stays "" (uncond)
  condition_noisy_latents            mirrors half the batch (--flip 1), never sprites with writing (_NO_FLIP)
  get_noise_prediction               self-conditioning on half the batch, bf16 autocast over fp32 weights
  get_loss_target / scale_loss       target eps - x0, weighted by the base model's outline-ring weights
  network setter                     keeps only the --blocks / --layers targets, A ~ N(0, 1/in) as LoRALinear,
                                     adapter scale alpha / rank, or alpha / sqrt(rank) with --rslora
  save_lora / load_lora              <module>.A / <module>.B with solstice_metadata.lora_metadata (the file
                                     train_lora.py writes, rsLoRA alpha convention included), plus the held-out
                                     validation loss at every save
  generate_single_image              generate.sample (30 Heun steps, CFG 4 to t = 0.75, self-conditioning)
"""

import inspect
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn

from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from toolkit.config_modules import GenerateImageConfig, ModelConfig
from toolkit.models.base_model import BaseModel
from toolkit.models.FakeVAE import FakeVAE
from toolkit.samplers.custom_flowmatch_sampler import CustomFlowMatchEulerDiscreteScheduler

DEFAULT_REPO = "ThalisAI/solstice-62m-pixel-art"
DEFAULT_RELEASE = "d62-1211"
SOLSTICE_FILES = ("model.py", "generate.py", "solstice_metadata.py", "train_lora.py")

# model_kwargs and their defaults (README: "model_kwargs")
DEFAULTS = {
    "solstice_dir": None,        # folder with model.py / generate.py / solstice_metadata.py / train_lora.py
    "release": DEFAULT_RELEASE,  # train_lora.py --model: d62-1211 (beta) | d62-1224 (1.0) | ...; its teacher and config
    "revision": None,            # Hugging Face branch / tag / commit of name_or_path (default: main)
    "checkpoint": None,          # any Solstice teacher .safetensors instead (absolute, or relative to solstice_dir)
    "config": None,              # model config for `checkpoint` (default: the file's "config" metadata)
    "text_encoder": None,        # generate.py --text-encoder: t5gemma (default), t5gemma-fp8, a repo id or folder
    "text_encoder_dtype": None,  # bf16 (GPU default) | fp8 | fp32; model.quantize_te: true also means fp8
    "text_device": None,         # where the text encoder runs (default: the training device)
    "blocks": "all+pix",         # train_lora.py --blocks: all | outer | core | all+pix
    "layers": "attn+mlp",        # train_lora.py --layers: attn+mlp | cross | cross+pixfull
    "alpha": None,               # train_lora.py --alpha: adapter scale alpha / rank (default: the rank, scale 1)
    "rslora": False,             # train_lora.py --rslora: scale alpha / sqrt(rank); needs alpha; the file stores
                                 # alpha * sqrt(rank) as its alpha, so every loader's alpha / rank gives that scale
    "flip": True,                # train_lora.py --flip: mirror half the sprites, side words swapped
    "self_cond": True,           # self-conditioning on half of each training batch (as the teacher was trained)
    "precision": "bf16",         # bf16 autocast over fp32 weights (train_lora.py default) | fp32
    "flow_shift": 1.0,           # train_lora.py --flow-shift (applied to timestep_type: sigmoid)
    "lora_init": "solstice",     # solstice: A ~ N(0, 1/in) like train_lora.py | toolkit: kaiming-uniform A
    "seed": 0,                   # seed for the A init
    "val_dir": None,             # held-out sprites (PNG + .txt) scored at every save, like --val-frac / --eval-every
    "val_max": 256,              # train_lora.py --val-max
    "train_fixed": True,         # also the fixed-noise loss on up to val_max training sprites (train_fixed)
    "sampler": "heun",           # preview sampler: heun (teacher default) | euler
    "preview_scale": 8,          # previews are upscaled (nearest) by this factor ...
    "preview_background": [180, 180, 190],  # ... over this colour; "transparent" keeps RGBA (needs format: png)
    "resume_metadata": True,     # also write ai-toolkit's training_info key, so a stopped job resumes at its step
}

# ai-toolkit lr_scheduler -> the kohya name train_lora.py writes
SCHEDULERS = {"constant_with_warmup": "constant_with_warmup", "constant": "constant", "cosine": "cosine",
              "linear": "linear", "cosine_with_restarts": "cosine_with_restarts"}


def lora_alpha(rank, alpha=None, rslora=False):
    """The alpha the adapters use and the file records, as train_lora.lora_alpha: plain LoRA alpha (default: the
    rank), scale alpha / rank; rsLoRA (Kalajdzievski 2023) scale alpha / sqrt(rank), stored as alpha * sqrt(rank) so
    alpha' / rank = alpha / sqrt(rank) for every loader (W += strength * alpha / rank * B @ A)."""
    if rslora:
        if not alpha:
            raise ValueError("model_kwargs.rslora needs an explicit model_kwargs.alpha (the scale is alpha / sqrt(rank))")
        return float(alpha) * math.sqrt(rank)
    return alpha or rank


def release_files(TL, release):
    """(teacher, config) paths of a release inside a Solstice folder: train_lora.MODELS when it knows the release
    (d62-1224 uses configs/d62-1211.json), else pytorch/<release>/teacher.safetensors and configs/<release>.json."""
    models = getattr(TL, "MODELS", {}) or {}
    if release in models:
        return models[release]
    return f"pytorch/{release}/teacher.safetensors", f"configs/{release}.json"


def _import_solstice(folder: Path):
    """Import model / generate / solstice_metadata / train_lora from a Solstice repository folder. They import each
    other by these plain names, so the folder goes on sys.path; a module of the same name loaded from somewhere else
    is an error rather than a silent mix."""
    folder = folder.resolve()
    missing = [f for f in SOLSTICE_FILES if not (folder / f).is_file()]
    if missing:
        raise FileNotFoundError(f"{folder} is not a Solstice repository folder (missing {', '.join(missing)})")
    for name in ("model", "generate", "solstice_metadata", "train_lora"):
        mod = sys.modules.get(name)
        if mod is not None and Path(getattr(mod, "__file__", "") or "").resolve().parent != folder:
            raise ImportError(f"a module named {name!r} is already loaded from {mod.__file__}; Solstice needs "
                              f"{folder / (name + '.py')}")
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    import generate as G
    import model as M
    import solstice_metadata as SM
    import train_lora as TL
    return G, M, SM, TL


def _resolve_repo(name_or_path: str, release: str, revision: Optional[str] = None) -> Path:
    """A local Solstice folder as is; otherwise a Hugging Face repo id, downloaded once (code, configs and the
    release's teacher only), at `revision` (default: main)."""
    p = Path(os.path.expanduser(name_or_path or ""))
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    patterns = list(SOLSTICE_FILES) + ["config.json", "configs/*.json", f"pytorch/{release}/teacher.safetensors"]
    return Path(snapshot_download(name_or_path, allow_patterns=patterns, revision=revision or None))


class _Options(dict):
    __getattr__ = dict.get


# --- modules ai-toolkit moves around ---------------------------------------------------------------------------------
class _PinnedDtype:
    """Mixin for the Solstice generator: ai-toolkit casts the model to train.dtype (and back to the BaseModel dtype
    before every prediction); the weights stay fp32 here, as in train_lora.py, and bf16 comes from autocast.
    .to() only moves devices. `dtype` reports what the toolkit expects, so it never re-casts."""

    _report_dtype = torch.float32

    @property
    def dtype(self):
        return self._report_dtype

    @property
    def device(self):
        return next(self.parameters()).device

    def to(self, *args, **kwargs):
        device, _dtype, non_blocking, _fmt = torch._C._nn._parse_to(*args, **kwargs)
        if device is None:
            return self
        return super().to(device, non_blocking=non_blocking)

    def enable_gradient_checkpointing(self):
        # LoRA training on a 62M model needs none; the toolkit's default `gradient_checkpointing: true` is a no-op
        pass


class SolsticeTextEncoder(nn.Module):
    """generate.TextEncoder (T5Gemma-2b, bf16 / fp8 / fp32, or a Prism stand-in) as a module the toolkit can move.
    Its dtype is fixed at load (an fp8 encoder must not be cast to bf16), so .to() only moves devices."""

    def __init__(self, encoder, report_dtype):
        super().__init__()
        self.wrapped = encoder              # generate.TextEncoder: tokenizer + encoder + its own device
        self.encoder = encoder.encoder      # registered, so the toolkit sees parameters / buffers
        self._report_dtype = report_dtype

    @property
    def dtype(self):
        return self._report_dtype

    @property
    def device(self):
        for t in self.encoder.parameters():
            return t.device
        for t in self.encoder.buffers():
            return t.device
        return torch.device("cpu")

    def to(self, *args, **kwargs):
        device, _dtype, non_blocking, _fmt = torch._C._nn._parse_to(*args, **kwargs)
        if device is not None:
            self.encoder.to(device)
            self.wrapped.device = torch.device(device)
        return self


class _SolsticeScheduler(CustomFlowMatchEulerDiscreteScheduler):
    """The toolkit's flow-matching scheduler; with timestep_type "sigmoid" its t is logit-normal(0, 1), the same as
    train_lora.py. flow_shift != 1 applies train_lora.py's --flow-shift map t' = s t / (1 + (s - 1) t)."""

    solstice_shift = 1.0

    def set_train_timesteps(self, num_timesteps, device, timestep_type="linear", latents=None, patch_size=1):
        ts = super().set_train_timesteps(num_timesteps, device, timestep_type, latents, patch_size)
        if timestep_type == "sigmoid" and self.solstice_shift != 1.0:
            t = self.timesteps / 1000.0
            s = self.solstice_shift
            self.timesteps = (s * t / (1 + (s - 1) * t) * 1000.0).to(self.timesteps.dtype)
            ts = self.timesteps
        return ts


class _Pipeline:
    """Generation needs no diffusers pipeline: generate_single_image runs generate.sample on the live model."""
    scheduler = None

    def set_progress_bar_config(self, **kwargs):
        pass


class _Backend:
    """generate.sample's backend interface over the live (LoRA-patched) training model."""

    guided = False

    def __init__(self, owner):
        self.owner = owner
        self.self_cond = bool(owner.model.self_cond)
        self.device = owner.device_torch

    def call(self, x, t, condition, guidance, sc=None):
        tokens, mask, pool = condition
        tt = torch.full((x.shape[0],), t, device=self.device)
        with self.owner._autocast():
            return self.owner.model(x, tt, pool, tokens, mask, sc=sc).float()


class _ValTexts:
    """train_lora.Texts' get() over captions encoded once at load."""

    def __init__(self, tok, mask, pool, device):
        self.tok, self.mask, self.pool, self.device = tok, mask, pool, device

    def get(self, ids):
        return (self.tok[ids].to(self.device).float(), self.mask[ids].to(self.device),
                self.pool[ids].to(self.device).float())


def _png_count(folder):
    try:
        return sum(1 for p in Path(folder).iterdir() if p.suffix.lower() == ".png")
    except OSError:
        return None


class SolsticeModel(BaseModel):
    arch = "solstice"
    use_old_lokr_format = False

    def __init__(self, device, model_config: ModelConfig, dtype="fp32", custom_pipeline=None, noise_scheduler=None,
                 **kwargs):
        super().__init__(device, model_config, dtype, custom_pipeline, noise_scheduler, **kwargs)
        self.is_flow_matching = True
        self.is_transformer = True
        # the LoRA network scans DiTBlocks; the network setter keeps the --blocks / --layers subset
        self.target_lora_modules = ["DiTBlock"]
        unknown = set(model_config.model_kwargs or {}) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown Solstice model_kwargs {sorted(unknown)}; known: {sorted(DEFAULTS)}")
        self.opts = _Options({**DEFAULTS, **(model_config.model_kwargs or {})})
        if self.opts.rslora and not self.opts.alpha:
            raise ValueError("model_kwargs.rslora needs an explicit model_kwargs.alpha (the scale is alpha / sqrt(rank))")
        self._te_cache = {}
        self._step = None          # per-step state: (batch, flip mask, loss weights)
        self._network_ready = set()
        self._process = None
        self._val = None
        self._val_log = []
        self.G = self.M = self.SM = self.TL = None

    # --- network: the toolkit assigns `sd.network = network` right after building it (before apply_to) ------------
    @property
    def network(self):
        return self.__dict__.get("_solstice_network")

    @network.setter
    def network(self, net):
        self.__dict__["_solstice_network"] = net
        if net is not None and id(net) not in self._network_ready and hasattr(net, "unet_loras"):
            self._network_ready.add(id(net))
            self._prepare_network(net)

    def _module_name(self, lora):
        name = lora.lora_name.replace("$$", ".")
        for prefix in ("transformer.", "lora_transformer_", "diffusion_model."):
            if name.startswith(prefix):
                name = name[len(prefix):]
        return name

    def _prepare_network(self, net):
        TL = self.TL
        if self.opts.blocks not in TL.BLOCKS or self.opts.layers not in TL.LAYERS:
            raise ValueError(f"blocks {self.opts.blocks!r} / layers {self.opts.layers!r}: this Solstice folder's "
                             f"train_lora.py knows blocks {sorted(TL.BLOCKS)} and layers {sorted(TL.LAYERS)}")
        stacks, names = TL.BLOCKS[self.opts.blocks], TL.LAYERS[self.opts.layers]
        # train_lora.FULL_STACKS: stacks that get every attn+mlp linear under this layer choice (cross+pixfull)
        full = (getattr(TL, "FULL_STACKS", {}) or {}).get(self.opts.layers, ())

        def wanted(l):
            name = self._module_name(l)
            stack = name.split(".")[0]
            return stack in stacks and any(name.endswith("." + k)
                                           for k in (TL.LAYERS["attn+mlp"] if stack in full else names))

        keep = [l for l in net.unet_loras if wanted(l)]
        dropped = len(net.unet_loras) - len(keep)
        net.unet_loras = keep
        if getattr(net, "text_encoder_loras", None):
            raise ValueError("Solstice LoRAs adapt the image model only: set train.train_text_encoder: false")
        if self.opts.lora_init == "solstice":
            g = torch.Generator().manual_seed(int(self.opts.seed or 0))
            with torch.no_grad():
                for l in keep:   # LoRALinear: A ~ N(0, 1 / in_features), B = 0
                    w = l.lora_down.weight
                    w.copy_(torch.randn(w.shape, generator=g) / math.sqrt(w.shape[1]))
                    l.lora_up.weight.zero_()
        # the toolkit's peft format pins alpha to the rank (network.linear_alpha is ignored for this arch); the
        # scale comes from model_kwargs.alpha / rslora instead, as train_lora.py --alpha / --rslora
        rank = int(getattr(net, "lora_dim", None) or 16)
        alpha = lora_alpha(rank, self.opts.alpha, self.opts.rslora)
        self.lora_alpha_value = alpha
        for l in keep:
            l._set_runtime_scale(float(alpha) / rank)
            l.alpha = torch.tensor(float(alpha))   # a registered buffer (int64 when alpha was the rank)
        # merging adapters into the weights for previews and back out again changes the fp32 base weights by
        # rounding each time; previews run with the adapters unmerged instead (the model is small)
        net.can_merge_in = False
        scale = (f"rsLoRA alpha {self.opts.alpha:g} / sqrt({rank}) = scale {alpha / rank:.4g}, saved as alpha {alpha:.6g}"
                 if self.opts.rslora else f"alpha {alpha:g}, scale {float(alpha) / rank:.4g}")
        print(f"Solstice LoRA: {len(keep)} adapted layers (--blocks {self.opts.blocks} --layers {self.opts.layers}, "
              f"rank {rank}, {scale}), {dropped} other DiTBlock linears left out", flush=True)

    # --- loading --------------------------------------------------------------------------------------------------
    @staticmethod
    def get_train_scheduler():
        return _SolsticeScheduler(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False)

    def get_bucket_divisibility(self):
        return 32

    def load_model(self):
        o = self.opts
        self.print_and_status_update("Loading Solstice")
        if o.solstice_dir:
            folder = Path(os.path.expanduser(o.solstice_dir))
        else:
            folder = _resolve_repo(self.model_config.name_or_path or DEFAULT_REPO, o.release, o.revision)
        G, M, SM, TL = _import_solstice(folder)
        self.G, self.M, self.SM, self.TL = G, M, SM, TL
        self.solstice_dir = folder

        if o.checkpoint:
            ck = Path(os.path.expanduser(o.checkpoint))
            ck = ck if ck.is_absolute() else folder / ck
            header, _ = SM.read_header(ck)
            ck_meta = header.get("__metadata__") or {}
            config = o.config or ck_meta.get("config")
            if not config:
                raise ValueError(f"{ck.name} names no config in its metadata: set model_kwargs.config")
            self.base_name = TL.teacher_name(ck_meta)
            self.base_hash = ck_meta.get("sshs_model_hash") or SM.data_hash(ck)
        else:
            weights, release_config = release_files(TL, o.release)
            ck = folder / weights
            if not ck.is_file():
                raise FileNotFoundError(f"{ck} not found: release {o.release!r} is not in this Solstice folder (use a "
                                        "newer copy, model_kwargs.revision, or model_kwargs.checkpoint)")
            config = o.config or release_config
            header, _ = SM.read_header(ck)
            ck_meta = header.get("__metadata__") or {}
            self.base_name, self.base_hash = f"{o.release} teacher", None
        cpath = Path(os.path.expanduser(config))
        cpath = cpath if cpath.is_file() else folder / config
        G.CONFIG = json.loads(cpath.read_text())   # template, constructor, sampling (train_lora.use_teacher does this)
        self.solstice_config = G.CONFIG
        self.checkpoint_path = ck
        TL.PRECISION = o.precision

        # --- the image model: fp32 weights, eval, frozen ---
        self.print_and_status_update(f"Loading Solstice teacher ({self.base_name})")
        Model = type("SolsticeTransformer", (_PinnedDtype, M.SolsticeGenerator), {})
        model = Model(**G.CONFIG["constructor"])
        from safetensors.torch import load_file
        model.load_state_dict(load_file(str(ck)), strict=True)
        model._report_dtype = self.torch_dtype
        model.to(self.device_torch)
        model.eval().requires_grad_(False)
        self.model = model

        # --- the text encoder ---
        te_dtype = o.text_encoder_dtype or ("fp8" if self.model_config.quantize_te else None)
        te_device = torch.device(o.text_device) if o.text_device else self.device_torch
        self.te_device_torch = te_device
        self.print_and_status_update(f"Loading text encoder ({o.text_encoder or G.TEXT_ENCODER}, {te_dtype or 'default dtype'})")
        enc = G.TextEncoder(o.text_encoder or G.TEXT_ENCODER, te_device, te_dtype)
        if enc.prism:
            raise ValueError("train with T5Gemma (text_encoder: t5gemma or t5gemma-fp8), the encoder Solstice was "
                             "trained with; Prism is a sampling stand-in")
        self.text_encoder = SolsticeTextEncoder(enc, self.te_torch_dtype)
        self.tokenizer = enc.tokenizer

        # --- no VAE: encode_images / decode_latents below do the pixel mapping ---
        vae = FakeVAE(scaling_factor=1.0)
        vae.config.latent_channels = 4
        self.vae = vae

        sched = _SolsticeScheduler(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False)
        sched.solstice_shift = float(o.flow_shift or 1.0)
        self.noise_scheduler = sched
        self.pipeline = _Pipeline()
        self._process = self._find_process()
        self._setup_val()
        self.print_and_status_update("Model Loaded")

    def _find_process(self):
        """The training process that is loading us (its train / network / dataset configs and job name go into the
        LoRA metadata, as train_lora.py records its flags). An upstream hook would pass these in; until then the
        caller's frame is the only place they live."""
        for info in inspect.stack()[1:]:
            s = info.frame.f_locals.get("self")
            if s is not None and hasattr(s, "train_config") and hasattr(s, "dataset_configs"):
                return s
        return None

    # --- pixels <-> model space -------------------------------------------------------------------------------------
    def encode_images(self, image_list: List[torch.Tensor], device=None, dtype=None):
        """[B, 4, 32, 32] RGBA in [-1, 1] -> RGB * opaque and alpha -1 / +1 (train_lora.to_x0 on the uint8 values)."""
        x = torch.stack(list(image_list)) if isinstance(image_list, (list, tuple)) else image_list
        device = device or self.device_torch
        if x.shape[1] != 4 or tuple(x.shape[-2:]) != (32, 32):
            raise ValueError(f"Solstice trains on 32x32 RGBA sprites; got a batch of shape {tuple(x.shape)}. Use "
                             "native 32 px art (downscaled images teach blurry pixels).")
        u8 = ((x.float() + 1) * 127.5).round()
        opaque = (u8[:, 3:4] > 127).float()
        rgb = (u8[:, :3] / 127.5 - 1) * opaque
        out = torch.cat([rgb, opaque * 2 - 1], 1)
        return out.to(device, dtype=dtype or torch.float32)

    def decode_latents(self, latents: torch.Tensor, device=None, dtype=None):
        return latents.to(device or self.device_torch, dtype=dtype or torch.float32)

    @property
    def load_rgba(self) -> bool:
        return True

    # --- text ---------------------------------------------------------------------------------------------------
    def _template(self, prompt):
        prompt = (prompt or "").strip()
        return self.TL.template(prompt) if prompt else ""   # the empty prompt is the unconditional one, unprefixed

    def _encode(self, strings):
        """(tok fp16 [64, 2304], mask bool [64], pool fp32 [2304]) per string on the CPU, cached: train_lora.Texts'
        encoding (padding zeroed, tokens stored in fp16, pool = masked mean of the stored tokens)."""
        todo = sorted({s for s in strings if s not in self._te_cache})
        enc = self.text_encoder.wrapped
        for i in range(0, len(todo), 64):
            part = todo[i:i + 64]
            with torch.inference_mode():
                batch = enc.tokenizer(part, padding="max_length", max_length=64, truncation=True,
                                      return_tensors="pt").to(enc.device)
                mask = batch.attention_mask.bool()
                hidden = enc.encoder(**batch).last_hidden_state.float()
                tok = torch.where(mask[..., None], hidden, 0.0).half().cpu()
                mask = mask.cpu()
            pool = tok.float().sum(1) / mask.sum(1).clamp(min=1)[:, None]
            for j, s in enumerate(part):
                self._te_cache[s] = (tok[j].clone(), mask[j].clone(), pool[j].clone())
        return [self._te_cache[s] for s in strings]

    def _no_flip(self, text):
        trig = self._trigger()
        if trig:
            text = text.replace(trig, " ")
        return bool(self.TL._NO_FLIP.search(text))

    def get_prompt_embeds(self, prompt) -> AdvancedPromptEmbeds:
        prompts = [prompt] if isinstance(prompt, str) or prompt is None else list(prompt)
        prompts = [p or "" for p in prompts]
        mirrored = [self.TL.mirror_text(p) if self.opts.flip else p for p in prompts]
        enc = self._encode([self._template(p) for p in prompts] + [self._template(m) for m in mirrored])
        n = len(prompts)
        dev = self.device_torch
        pe = AdvancedPromptEmbeds(
            text_embeds=[e[0].to(dev) for e in enc[:n]], mask=[e[1].to(dev) for e in enc[:n]],
            pool=[e[2].to(dev) for e in enc[:n]],
            mirror_embeds=[e[0].to(dev) for e in enc[n:]], mirror_mask=[e[1].to(dev) for e in enc[n:]],
            mirror_pool=[e[2].to(dev) for e in enc[n:]],
        )
        pe.frozen_dtype_keys = ["mask", "mirror_mask"]
        return pe

    def inject_trigger_into_prompt(self, prompt, trigger=None, to_replace_list=None, add_if_not_present=False):
        """train_lora.with_trigger: "<trigger>, <caption>". A dropped (empty) caption stays empty, the unconditional
        prompt, as train_lora.py's caption dropout; [trigger] / [name] in a prompt are replaced either way."""
        prompt = prompt or ""
        trigger = (trigger or "").strip()
        for token in ["[trigger]", "[name]"] + list(to_replace_list or []):
            prompt = prompt.replace(token, trigger)
        if trigger and add_if_not_present and prompt.strip() and trigger not in prompt:
            prompt = self.TL.with_trigger(trigger, prompt.strip())
        return prompt

    def _trigger(self):
        p = self._process
        return (getattr(p, "trigger_word", None) or "").strip() if p is not None else ""

    @staticmethod
    def _stack(embeds, key, n, dtype=None):
        v = embeds[key] if key in embeds else None
        if v is None:
            return None
        t = torch.stack(v) if isinstance(v, list) else v
        if t.shape[0] == 1 and n > 1:
            t = t.expand(n, *t.shape[1:])
        return t if dtype is None else t.to(dtype)

    def _condition(self, embeds, n, flip=None):
        dev = self.device_torch
        tok = self._stack(embeds, "text_embeds", n, torch.float32).to(dev)
        mask = self._stack(embeds, "mask", n).to(dev).bool()
        pool = self._stack(embeds, "pool", n, torch.float32).to(dev)
        if flip is not None and flip.any() and "mirror_embeds" in embeds:
            f = flip.to(dev)
            tok = torch.where(f[:, None, None], self._stack(embeds, "mirror_embeds", n, torch.float32).to(dev), tok)
            mask = torch.where(f[:, None], self._stack(embeds, "mirror_mask", n).to(dev).bool(), mask)
            pool = torch.where(f[:, None], self._stack(embeds, "mirror_pool", n, torch.float32).to(dev), pool)
        return tok, mask, pool

    # --- training ------------------------------------------------------------------------------------------------
    def _autocast(self):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                              enabled=self.device_torch.type == "cuda" and self.opts.precision == "bf16")

    def _noflip_names(self, folder):
        cache = self.__dict__.setdefault("_noflip_cache", {})
        if folder not in cache:
            p = Path(folder) / "noflip.txt"
            cache[folder] = {l.strip() for l in p.read_text().splitlines() if l.strip()} if p.is_file() else set()
        return cache[folder]

    def condition_noisy_latents(self, latents: torch.Tensor, batch):
        """train_lora.py --flip 1: each sprite is mirrored with probability 1/2 (with its side words swapped), unless
        its caption mentions writing or its folder's noflip.txt lists it. Mirroring x_t = (1 - t) x0 + t eps mirrors
        x0 and eps together, so the toolkit's noise draw is reused; the target and the caption follow in
        get_loss_target / get_noise_prediction."""
        self._step = None
        if not self.opts.flip or batch is None or latents.shape[0] != len(batch.file_items):
            return latents
        ok = []
        for fi in batch.file_items:
            if getattr(fi, "flip_x", False) and not self.__dict__.get("_warned_flip_x"):
                print("Solstice: dataset flip_x is on; the model already mirrors sprites (model_kwargs.flip), so "
                      "flip_x mirrors without swapping left/right in captions. Turn flip_x off.", flush=True)
                self._warned_flip_x = True
            name = os.path.basename(fi.path)
            ok.append(not self._no_flip(fi.raw_caption or "") and name not in self._noflip_names(os.path.dirname(fi.path)))
        flip = torch.tensor(ok) & (torch.rand(len(ok)) < 0.5)
        self._step = {"batch": batch, "flip": flip}
        if flip.any():
            f = flip.to(latents.device)[:, None, None, None]
            latents = torch.where(f, latents.flip(-1), latents)
        return latents

    def _step_flip(self, batch, n):
        st = self._step
        if st is not None and batch is not None and st["batch"] is batch and len(st["flip"]) == n:
            return st["flip"]
        return None

    def get_noise_prediction(self, latent_model_input: torch.Tensor, timestep: torch.Tensor, text_embeddings,
                             batch=None, **kwargs):
        x = latent_model_input.to(self.device_torch, torch.float32)
        n = x.shape[0]
        t = (timestep.to(self.device_torch, torch.float32) / 1000.0).reshape(-1)
        if t.numel() == 1 and n > 1:
            t = t.expand(n)
        tok, mask, pool = self._condition(text_embeddings, n, self._step_flip(batch, n))
        sc = torch.zeros_like(x)
        with self._autocast():
            if self.opts.self_cond and self.model.self_cond and batch is not None and torch.is_grad_enabled():
                # train_lora.py: x0 estimate from a gradient-free pass, fed back on a random half of the batch
                with torch.no_grad():
                    v0 = self.model(x, t, pool, tok, mask, sc=torch.zeros_like(x))
                est = (x - t[:, None, None, None] * v0.float()).clamp(-1, 1)
                sel = (torch.rand(n, device=x.device) < 0.5)[:, None, None, None]
                sc = torch.where(sel, est, sc)
            v = self.model(x, t, pool, tok, mask, sc=sc)
        return v.float()

    def get_loss_target(self, *args, **kwargs):
        noise, batch = kwargs.get("noise"), kwargs.get("batch")
        x0 = batch.latents.float()
        target = noise.float() - x0
        flip = self._step_flip(batch, x0.shape[0])
        if flip is not None and flip.any():
            f = flip.to(x0.device)[:, None, None, None]
            target = torch.where(f, target.flip(-1), target)
            x0 = torch.where(f, x0.flip(-1), x0)
        if self._step is not None and self._step.get("batch") is batch:
            self._step["weights"] = self.TL.loss_weights(x0)
        return target.detach()

    def scale_loss(self, loss):
        """The base model's loss weighting (train_lora.loss_weights): RGB 0.15 on the background, 1 on the sprite,
        +0.5 on the outline ring; alpha 1 + ring. The toolkit then means over every element, as train_lora.py."""
        st = self._step
        if st is not None and "weights" in st and st["weights"].shape == loss.shape:
            return loss * st.pop("weights").to(loss.dtype)
        return loss

    # --- sampling ------------------------------------------------------------------------------------------------
    def get_generation_pipeline(self):
        return _Pipeline()

    def generate_single_image(self, pipeline, gen_config: GenerateImageConfig, conditional_embeds,
                              unconditional_embeds, generator, extra):
        G = self.G
        cond = self._condition(conditional_embeds, 1)
        uncond = self._condition(unconditional_embeds, 1)
        steps = int(gen_config.num_inference_steps or G.teacher_sampling(G.CONFIG)[0])
        x = G.sample(_Backend(self), cond, uncond, steps, float(gen_config.guidance_scale), int(gen_config.seed),
                     self.opts.sampler)
        sprite = G.to_image(x)
        return self._preview(sprite, gen_config)

    def _preview(self, sprite, gen_config):
        from PIL import Image
        z = max(1, int(self.opts.preview_scale or 1))
        bg = self.opts.preview_background
        if bg == "transparent" and str(getattr(gen_config, "output_ext", "png")).lower() == "png":
            out = sprite
        else:
            bg = bg if isinstance(bg, (list, tuple)) else DEFAULTS["preview_background"]
            out = Image.new("RGBA", sprite.size, tuple(int(c) for c in bg[:3]) + (255,))
            out.alpha_composite(sprite)
            out = out.convert("RGB")
        return out.resize((32 * z, 32 * z), Image.NEAREST) if z > 1 else out

    # --- validation (train_lora.py --val-frac / --eval-every; scored at every save) ------------------------------
    def _read_folder(self, folder):
        return self.TL.read_folder(folder, names=True)

    def _setup_val(self):
        o, TL = self.opts, self.TL
        if not o.val_dir:
            return
        trig = self._trigger()
        images, texts, _files = self._read_folder(o.val_dir)
        images, texts = images[:o.val_max], texts[:o.val_max]
        caps = [TL.template(TL.with_trigger(trig, t)) for t in texts]
        sets = {"val": (images, caps)}
        p = self._process
        if o.train_fixed and p is not None:
            # train_fixed: the same fixed evaluation on training sprites (train_lora.py: randperm(seed 7)[:val_max])
            folders = [d.folder_path for d in p.dataset_configs if not d.is_reg and d.folder_path]
            if len(folders) == 1:
                ti, tt, _ = self._read_folder(folders[0])
                pick = torch.randperm(len(tt), generator=torch.Generator().manual_seed(7))[:min(len(tt), o.val_max)]
                sets["train_fixed"] = (ti[pick.numpy()], [TL.template(TL.with_trigger(trig, tt[i])) for i in pick.tolist()])
        self._val = {}
        for key, (imgs, cs) in sets.items():
            enc = self._encode(cs)
            texts_obj = _ValTexts(torch.stack([e[0] for e in enc]), torch.stack([e[1] for e in enc]),
                                  torch.stack([e[2] for e in enc]), self.device_torch)
            self._val[key] = (TL.to_x0(imgs, self.device_torch), texts_obj)
        base = self._evaluate()
        print(f"Solstice validation: {len(caps)} held-out sprites from {o.val_dir}; base model (step 0) {base}",
              flush=True)
        self._val_log.append({"step": 0, **base})

    @torch.no_grad()
    def _evaluate(self):
        if not self._val:
            return {}
        TL = self.TL
        net = self.network
        prev = (net.is_active, net._multiplier) if net is not None else None
        if net is not None:
            if net.is_merged_in:
                net.merge_out()
            net.is_active = True
            net.multiplier = 1.0   # one scalar: the eval batch size differs from the training batch
        try:
            rec = {}
            x0, text = self._val["val"]
            val, by_t = TL.fixed_eval(self.model, text, x0, torch.arange(len(x0)), self.device_torch, by_t=True)
            rec["val"] = round(val, 6)
            if "train_fixed" in self._val:
                tx0, ttext = self._val["train_fixed"]
                rec["train_fixed"] = round(TL.fixed_eval(self.model, ttext, tx0, torch.arange(len(tx0)),
                                                         self.device_torch), 6)
            rec["val_by_t"] = {k: round(v, 6) for k, v in by_t.items()}
            return rec
        finally:
            if net is not None:
                net.is_active = prev[0]
                net.multiplier = prev[1]

    # --- saving / loading LoRAs ----------------------------------------------------------------------------------
    def _meta_args(self, step, val_loss, save_dtype):
        p, o, TL = self._process, self.opts, self.TL
        tc = getattr(p, "train_config", None)
        nc = getattr(p, "network_config", None)
        datasets = list(getattr(p, "dataset_configs", None) or [])
        train_sets = [d for d in datasets if not d.is_reg]
        reg_sets = [d for d in datasets if d.is_reg]
        trig = self._trigger()
        rank = int(getattr(self.network, "lora_dim", None) or getattr(nc, "linear", 16) or 16)
        alpha = lora_alpha(rank, o.alpha, o.rslora)
        sched = getattr(tc, "lr_scheduler", None)
        sparams = dict(getattr(tc, "lr_scheduler_params", None) or {})
        warmup = sparams.get("num_warmup_steps") if sched == "constant_with_warmup" else None
        oparams = dict(getattr(tc, "optimizer_params", None) or {})
        opt = str(getattr(tc, "optimizer", "adamw") or "adamw")
        counts = [_png_count(d.folder_path) for d in train_sets]
        reg_counts = [_png_count(d.folder_path) for d in reg_sets]
        meta = dict(
            base=self.base_name, base_hash=self.base_hash, rank=rank, alpha=alpha, blocks=o.blocks, layers=o.layers,
            trigger=trig, train_sprites=sum(c or 0 for c in counts) or None, train_steps=step,
            prior_frac=0.5 if reg_sets else 0.0, prior_images=sum(c or 0 for c in reg_counts) if reg_sets else None,
            lr=getattr(tc, "lr", None), warmup=warmup,
            batch=(getattr(tc, "batch_size", 0) or 0) * max(1, int(getattr(tc, "gradient_accumulation", 1) or 1)) or None,
            seed=int(o.seed or 0), flip=bool(o.flip), name=getattr(getattr(p, "job", None), "name", None),
            flow_shift=float(o.flow_shift or 1.0),
            mixed_precision=o.precision if self.device_torch.type == "cuda" else "fp32",
            optimizer={"adamw": "AdamW", "adam": "Adam"}.get(opt.lower(), opt),
            scheduler=SCHEDULERS.get(sched, sched) if sched else "constant",
            weight_decay=oparams.get("weight_decay", 0.0),
            caption_dropout=train_sets[0].caption_dropout_rate if train_sets else None,
            init_b=0.0, init_compensate=False,
            caption=TL.template(TL.with_trigger(trig, "<caption>")),
            val_loss=val_loss,
            **self._init_lora_meta(nc),
        )
        if o.rslora:   # train_lora.py --rslora: the file's alpha is alpha * sqrt(rank); these record the choice
            meta.update(rslora="true", rslora_alpha=f"{float(o.alpha):g}")
        if save_dtype == torch.bfloat16:
            meta["save_dtype"] = "bf16"
        elif save_dtype == torch.float16:
            meta["save_dtype"] = "fp16"
        return meta

    def _init_lora_meta(self, nc):
        """network.pretrained_lora_path is train_lora.py --init-lora (a warm start): the parent's file name and
        tensor-data hash, never its path. The toolkit counts the continuation's steps from 0."""
        path = getattr(nc, "pretrained_lora_path", None)
        if not path or not Path(path).is_file():
            return {}
        cache = self.__dict__.setdefault("_init_lora_cache", {})
        if path not in cache:
            header, _ = self.SM.read_header(Path(path))
            m = header.get("__metadata__") or {}
            cache[path] = dict(init_lora=Path(path).name, init_lora_hash=m.get("sshs_model_hash") or self.SM.data_hash(Path(path)))
        return cache[path]

    def save_lora(self, state_dict, output_path, metadata):
        """Write the file train_lora.py writes: <module>.A [rank, in] and <module>.B [out, rank] (peft lora_A /
        lora_B), with solstice_metadata.lora_metadata: alpha = model_kwargs.alpha (default the rank), or
        alpha * sqrt(rank) with rslora. Local paths never enter the file."""
        tensors = {}
        for k, v in state_dict.items():
            name = k
            for prefix in ("transformer.", "diffusion_model."):
                if name.startswith(prefix):
                    name = name[len(prefix):]
            if name.endswith(".lora_A.weight"):
                tensors[name[:-len(".lora_A.weight")] + ".A"] = v.contiguous()
            elif name.endswith(".lora_B.weight"):
                tensors[name[:-len(".lora_B.weight")] + ".B"] = v.contiguous()
            elif name.endswith(".alpha"):
                continue
            else:
                raise ValueError(f"Solstice LoRAs hold only lora_A / lora_B tensors; got {k}")
        info = metadata.get("training_info") if metadata else None
        try:
            info = json.loads(info) if isinstance(info, str) else (info or {})
        except ValueError:
            info = {}
        step = int(info.get("step", 0) or 0)
        final = not re.search(r"_\d{6,}\.safetensors$", str(output_path))
        if final and self._process is not None:
            step = max(step, int(self._process.train_config.steps))
        rec = None
        if self._val:
            rec = {"step": step, **self._evaluate()}
            self._val_log.append(rec)
            print(f"Solstice validation at step {step}: {rec}", flush=True)
            self._write_val_log(Path(output_path).parent)
            p = self._process
            if p is not None and hasattr(p, "additional_logs"):
                p.additional_logs["solstice/val"] = rec["val"]
                if "train_fixed" in rec:
                    p.additional_logs["solstice/train_fixed"] = rec["train_fixed"]
        dtype = next(iter(tensors.values())).dtype if tensors else torch.float32
        # train_lora.py records val_loss in the numbered saves only, not in the final lora.safetensors
        meta = self.SM.lora_metadata(**self._meta_args(step, rec["val"] if rec and not final else None, dtype))
        if self.opts.resume_metadata and info:
            meta["training_info"] = json.dumps(info)
        self.SM.save_safetensors(tensors, str(output_path), meta)

    def _write_val_log(self, folder):
        log = self._val_log
        (folder / "solstice_val.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
        scored = [r for r in log[1:] if "val" in r] or [r for r in log if "val" in r]
        if scored:
            best = min(scored, key=lambda r: r["val"])
            (folder / "solstice_val_best.json").write_text(json.dumps({"best": best, "curve": log}, indent=1))

    def load_lora(self, path):
        """A Solstice LoRA file (ours or train_lora.py's) as the toolkit's peft keys, for resuming or
        network.pretrained_lora_path."""
        from safetensors import safe_open
        from safetensors.torch import load_file
        with safe_open(str(path), framework="pt", device="cpu") as f:
            self._check_lora_scale(path, dict(f.metadata() or {}))
        sd = load_file(str(path))
        out = {}
        for k, v in sd.items():
            if k.endswith(".A"):
                out[f"transformer.{k[:-2]}.lora_A.weight"] = v
            elif k.endswith(".B"):
                out[f"transformer.{k[:-2]}.lora_B.weight"] = v
            else:
                out[k] = v
        return out

    def _check_lora_scale(self, path, m):
        """A Solstice LoRA continued here must have this job's adapter scale, blocks and layers (train_lora.py
        load_init_lora's check): a train_lora.py --rslora file needs rslora: true and the same alpha."""
        if m.get("format") != getattr(self.SM, "LORA_FORMAT", None) or not m.get("rank") or not m.get("alpha"):
            return
        o = self.opts
        f_rank, f_alpha = int(m["rank"]), float(m["alpha"])
        want = float(lora_alpha(f_rank, o.alpha, o.rslora))
        if abs(f_alpha - want) > 1e-6 * max(1.0, want):
            hint = (f" (an rsLoRA file: set model_kwargs rslora: true, alpha: {m['rslora_alpha']})"
                    if m.get("rslora_alpha") else f" (set model_kwargs alpha: {f_alpha:g}, rslora: false)")
            raise ValueError(f"{Path(path).name}: rank {f_rank} / alpha {f_alpha:g} does not match this job's scale "
                             f"(alpha {o.alpha}, rslora {bool(o.rslora)} -> alpha {want:g}){hint}")
        if (m.get("blocks"), m.get("layers")) != (o.blocks, o.layers):
            raise ValueError(f"{Path(path).name}: blocks {m.get('blocks')} / layers {m.get('layers')} do not match "
                             f"model_kwargs blocks {o.blocks} / layers {o.layers}")

    # --- bookkeeping ---------------------------------------------------------------------------------------------
    def get_model_has_grad(self):
        return False

    def get_te_has_grad(self):
        return False

    def save_model(self, output_path, meta, save_dtype):
        raise NotImplementedError("Solstice in ai-toolkit trains LoRAs; full fine-tunes use the Solstice repository's "
                                  "train_model.py")

    def get_base_model_version(self):
        return f"solstice-{self.opts.release}" if not self.opts.checkpoint else "solstice"

    def get_transformer_block_names(self) -> Optional[List[str]]:
        return list(self.TL.BLOCKS["all+pix"]) if self.TL else ["outer_encoder", "bottleneck", "outer_decoder",
                                                               "pix_blocks"]
