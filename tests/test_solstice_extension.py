"""Unit tests for the Solstice ai-toolkit extension (CPU only; no checkpoint or text encoder needed).

    AITK_DIR=~/ai-toolkit SOLSTICE_DIR=~/solstice-62m-pixel-art ~/ai-toolkit/venv/bin/python -m pytest tests -q

AITK_DIR is an ai-toolkit checkout with this extension in extensions/solstice (or a symlink to it); SOLSTICE_DIR is
a Solstice repository folder (model.py, generate.py, solstice_metadata.py, train_lora.py).
"""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

AITK = Path(os.path.expanduser(os.environ.get("AITK_DIR", ""))) if os.environ.get("AITK_DIR") else None
SOLSTICE = Path(os.path.expanduser(os.environ.get("SOLSTICE_DIR", ""))) if os.environ.get("SOLSTICE_DIR") else None
pytestmark = pytest.mark.skipif(not (AITK and SOLSTICE and (AITK / "toolkit").is_dir()),
                                reason="set AITK_DIR and SOLSTICE_DIR")


@pytest.fixture(scope="module")
def ext():
    sys.path.insert(0, str(AITK))
    from extensions.solstice import solstice_model as SMod
    G, M, SM, TL = SMod._import_solstice(SOLSTICE)
    G.CONFIG = json.loads((SOLSTICE / "configs" / "d62-1211.json").read_text())
    return SMod, G, M, SM, TL


@pytest.fixture()
def model(ext):
    """A SolsticeModel without load_model: just what the hooks under test read."""
    SMod, G, M, SM, TL = ext
    m = SMod.SolsticeModel.__new__(SMod.SolsticeModel)
    m.__dict__.update(opts=SMod._Options(dict(SMod.DEFAULTS)), G=G, M=M, SM=SM, TL=TL, _step=None, _val=None,
                      _val_log=[], _network_ready=set(), _te_cache={}, device_torch=torch.device("cpu"),
                      _process=SimpleNamespace(trigger_word="postage stamp", train_config=SimpleNamespace(steps=1500)),
                      base_name="d62-1211 teacher", base_hash=None)
    return m


def test_encode_images_matches_to_x0(model, ext):
    TL = ext[4]
    rng = np.random.default_rng(0)
    rgba = rng.integers(0, 256, (3, 32, 32, 4), dtype=np.uint8)
    rgba[..., 3] = np.where(rng.random((3, 32, 32)) < 0.5, 0, 255)
    rgba[0, 0, 0, 3] = 128   # threshold: > 127 is opaque
    tensor = torch.from_numpy(rgba).permute(0, 3, 1, 2).float() / 255 * 2 - 1   # the toolkit's ToTensor + rescale
    ours = model.encode_images(tensor)
    ref = TL.to_x0(rgba, torch.device("cpu"))
    assert torch.allclose(ours, ref, atol=1e-6)


def test_trigger_and_template(model):
    assert model.inject_trigger_into_prompt("red apple", "postage stamp", add_if_not_present=True) == \
        "postage stamp, red apple"
    assert model.inject_trigger_into_prompt("", "postage stamp", add_if_not_present=True) == ""   # dropped caption
    assert model.inject_trigger_into_prompt("red apple", "postage stamp", add_if_not_present=False) == "red apple"
    assert model.inject_trigger_into_prompt("[trigger], red apple", "postage stamp") == "postage stamp, red apple"
    assert model._template("postage stamp, red apple") == "pixel art, 32px, postage stamp, red apple"
    assert model._template("") == ""


def test_no_flip_ignores_trigger(model):
    assert model._no_flip("the word HELLO on a sign")
    assert not model._no_flip("red apple, facing left")


def test_flip_mirrors_target_and_weights(model, ext):
    TL = ext[4]
    x0 = torch.randn(4, 4, 32, 32).clamp(-1, 1)
    x0[:, 3] = torch.where(x0[:, 3] > 0, 1.0, -1.0)
    noise = torch.randn_like(x0)
    files = [SimpleNamespace(path=f"/nonexistent/{i}.png", raw_caption="red apple facing left", flip_x=False)
             for i in range(4)]
    batch = SimpleNamespace(file_items=files, latents=x0)
    torch.manual_seed(1)
    xt = 0.5 * x0 + 0.5 * noise
    out = model.condition_noisy_latents(xt.clone(), batch)
    flip = model._step["flip"]
    target = model.get_loss_target(noise=noise, batch=batch)
    for i in range(4):
        if flip[i]:
            assert torch.equal(out[i], xt[i].flip(-1))
            assert torch.allclose(target[i], (noise[i] - x0[i]).flip(-1))
        else:
            assert torch.equal(out[i], xt[i])
    loss = torch.ones_like(x0)
    w = model.scale_loss(loss)
    x0f = torch.where(flip[:, None, None, None], x0.flip(-1), x0)
    assert torch.allclose(w, TL.loss_weights(x0f))


def test_save_and_load_keys(model, ext, tmp_path):
    SM = ext[3]
    sd = {"transformer.outer_encoder.0.self_attn.qkv.lora_A.weight": torch.randn(16, 384),
          "transformer.outer_encoder.0.self_attn.qkv.lora_B.weight": torch.randn(1152, 16)}
    model._process = None
    model.__dict__["_solstice_network"] = SimpleNamespace(lora_dim=16)
    path = tmp_path / "x_000000250.safetensors"
    model.save_lora(sd, str(path), {"training_info": json.dumps({"step": 250, "epoch": 1})})
    from safetensors import safe_open
    with safe_open(str(path), "pt") as f:
        keys, meta = sorted(f.keys()), f.metadata()
    assert keys == ["outer_encoder.0.self_attn.qkv.A", "outer_encoder.0.self_attn.qkv.B"]
    assert meta["rank"] == "16" and meta["alpha"] == "16" and meta["blocks"] == "all+pix"
    assert meta["format"] == SM.LORA_FORMAT and meta["train_steps"] == "250"
    assert json.loads(meta["training_info"])["step"] == 250
    assert not any("/home/" in v or "/mnt/" in v for v in meta.values())
    back = model.load_lora(str(path))
    assert set(back) == set(sd)
    assert torch.equal(back["transformer.outer_encoder.0.self_attn.qkv.lora_B.weight"],
                       sd["transformer.outer_encoder.0.self_attn.qkv.lora_B.weight"])


# --- d62-1224, --layers cross+pixfull, --alpha / --rslora parity with train_lora.py -----------------------------------
def test_release_files(ext):
    SMod, TL = ext[0], ext[4]
    if "d62-1224" not in getattr(TL, "MODELS", {}):
        pytest.skip("this Solstice folder predates d62-1224")
    assert SMod.release_files(TL, "d62-1224") == ("pytorch/d62-1224/teacher.safetensors", "configs/d62-1211.json")
    assert SMod.release_files(TL, "d62-1211") == ("pytorch/d62-1211/teacher.safetensors", "configs/d62-1211.json")
    assert SMod.release_files(TL, "x99-0101") == ("pytorch/x99-0101/teacher.safetensors", "configs/x99-0101.json")


@pytest.mark.parametrize("rank,alpha,rslora", [(16, None, False), (16, 8.0, False), (128, None, False),
                                               (16, 4.0, True), (128, 16.0, True), (128, 1.5, True)])
def test_lora_alpha_matches_train_lora(ext, rank, alpha, rslora):
    SMod, TL = ext[0], ext[4]
    if not hasattr(TL, "lora_alpha"):
        pytest.skip("this Solstice folder predates --rslora")
    a = SimpleNamespace(rank=rank, alpha=alpha or 0, rslora=rslora)
    assert SMod.lora_alpha(rank, alpha, rslora) == TL.lora_alpha(a)


def test_rslora_needs_alpha(ext):
    SMod = ext[0]
    with pytest.raises(ValueError):
        SMod.lora_alpha(16, None, True)


def _generator(ext):
    G, M = ext[1], ext[2]
    torch.manual_seed(0)
    return M.SolsticeGenerator(**G.CONFIG["constructor"]).eval()


class _FakeNetwork:
    """What _prepare_network reads from the toolkit's LoRASpecialNetwork: unet_loras, lora_dim, can_merge_in."""

    def __init__(self, model, rank):
        from toolkit.lora_special import LoRAModule
        self.lora_dim = rank
        self.is_active, self.is_merged_in, self._multiplier = True, False, 1.0
        self.network_type = "lora"
        self.text_encoder_loras = []
        self.unet_loras = []
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear) and name.split(".")[0] in ("outer_encoder", "bottleneck",
                                                                           "outer_decoder", "pix_blocks"):
                # the toolkit's peft names: "transformer$$<module path with $$>"
                self.unet_loras.append(LoRAModule("transformer$$" + name.replace(".", "$$"), mod, lora_dim=rank,
                                                  alpha=rank, network=self))


@pytest.mark.parametrize("blocks,layers", [("all+pix", "attn+mlp"), ("all+pix", "cross"),
                                           ("all+pix", "cross+pixfull"), ("all", "attn+mlp"), ("core", "cross")])
def test_network_targets_match_train_lora(model, ext, blocks, layers):
    TL = ext[4]
    if layers not in TL.LAYERS:
        pytest.skip(f"this Solstice folder has no --layers {layers}")
    model.opts.update(blocks=blocks, layers=layers)
    net = _FakeNetwork(_generator(ext), 16)
    model._prepare_network(net)
    ours = sorted(model._module_name(l) for l in net.unet_loras)
    ref = sorted(TL.add_adapters(_generator(ext), 16, 16, blocks, layers))
    assert ours == ref and ours


def _save_both(model, ext, tmp_path, rank, alpha, rslora):
    """The same A / B saved by the extension (from the toolkit's LoRA modules) and by train_lora.save_lora (from
    its own adapters), with each side's own alpha logic. -> (ext path, ref path, network, train_lora adapters)."""
    TL = ext[4]
    model.opts.update(blocks="all+pix", layers="attn+mlp", alpha=alpha, rslora=rslora)
    base = _generator(ext)
    net = _FakeNetwork(base, rank)
    model._prepare_network(net)
    g = torch.Generator().manual_seed(3)
    sd = {}
    for l in net.unet_loras:
        with torch.no_grad():
            l.lora_up.weight.copy_(torch.randn(l.lora_up.weight.shape, generator=g) * 0.02)
        name = model._module_name(l)
        sd[f"transformer.{name}.lora_A.weight"] = l.lora_down.weight.detach().clone()
        sd[f"transformer.{name}.lora_B.weight"] = l.lora_up.weight.detach().clone()
        sd[f"transformer.{name}.alpha"] = l.alpha.clone()
    model._process = None
    model.__dict__["_solstice_network"] = net
    ext_path = tmp_path / "aitk.safetensors"
    model.save_lora(sd, str(ext_path), {})

    a = SimpleNamespace(rank=rank, alpha=alpha or 0, rslora=rslora)
    ref_alpha = TL.lora_alpha(a) if hasattr(TL, "lora_alpha") else (a.alpha or a.rank)   # older: --alpha or rank
    adapters = TL.add_adapters(_generator(ext), rank, ref_alpha, "all+pix", "attn+mlp")
    with torch.no_grad():
        for n, m in adapters.items():
            m.A.copy_(sd[f"transformer.{n}.lora_A.weight"])
            m.B.copy_(sd[f"transformer.{n}.lora_B.weight"])
    meta = dict(base="d62-1224 teacher", base_hash=None, rank=rank, alpha=ref_alpha, blocks="all+pix",
                layers="attn+mlp", trigger="postage stamp", train_sprites=None, train_steps=1500,
                **(dict(rslora="true", rslora_alpha=f"{alpha:g}") if rslora else {}))
    ref_path = tmp_path / "ref.safetensors"
    TL.save_lora(adapters, str(ref_path), meta)
    return ext_path, ref_path, net, adapters


@pytest.mark.parametrize("rank,alpha,rslora", [(16, None, False), (16, 8.0, True), (128, 16.0, True), (32, 8.0, False)])
def test_saved_scale_merges_like_train_lora(model, ext, tmp_path, rank, alpha, rslora):
    """CPU check: an adapter saved by the extension merges through the public generate.py merge_lora with the scale
    it trained at (the toolkit module's alpha / sqrt(rank) for rsLoRA), and to the same weights as train_lora.py's
    file for the same A / B."""
    G, TL = ext[1], ext[4]
    if rslora and not hasattr(TL, "lora_alpha"):
        pytest.skip("this Solstice folder predates --rslora")
    ext_path, ref_path, net, _ = _save_both(model, ext, tmp_path, rank, alpha, rslora)
    from safetensors import safe_open
    with safe_open(str(ext_path), "pt") as f:
        em = f.metadata()
    with safe_open(str(ref_path), "pt") as f:
        rm = f.metadata()
    for k in ("rank", "alpha", "ss_network_dim", "ss_network_alpha", "rslora", "rslora_alpha"):
        assert em.get(k) == rm.get(k), k
    want_scale = (alpha / rank ** 0.5) if rslora else ((alpha or rank) / rank)
    assert float(em["alpha"]) / float(em["rank"]) == pytest.approx(want_scale, rel=1e-6)
    if rslora:
        assert em["rslora"] == "true" and em["rslora_alpha"] == f"{alpha:g}"

    merged_ext, merged_ref, base = _generator(ext), _generator(ext), _generator(ext)
    G.merge_lora(merged_ext, ext_path, 1.0)
    G.merge_lora(merged_ref, ref_path, 1.0)
    mods_e, mods_r, mods_b = (dict(m.named_modules()) for m in (merged_ext, merged_ref, base))
    for l in net.unet_loras:
        name = model._module_name(l)
        assert torch.equal(mods_e[name].weight, mods_r[name].weight), name
        assert l.scale == pytest.approx(want_scale, rel=1e-6)
        xin = torch.randn(3, mods_b[name].in_features, generator=torch.Generator().manual_seed(5))
        with torch.no_grad():
            trained = mods_b[name](xin) + l._call_forward(xin)        # what the toolkit trained: W x + scale B A x
            loaded = mods_e[name](xin)                                 # W' = W + alpha / rank * B @ A from the file
        assert torch.allclose(trained, loaded, atol=1e-5, rtol=1e-4), name


def test_load_lora_scale_check(model, ext, tmp_path):
    TL = ext[4]
    if not hasattr(TL, "lora_alpha"):
        pytest.skip("this Solstice folder predates --rslora")
    _, ref_path, _, _ = _save_both(model, ext, tmp_path, 16, 8.0, True)
    model.opts.update(alpha=8.0, rslora=True)
    assert model.load_lora(str(ref_path))                     # the same scale: a warm start / resume is fine
    model.opts.update(alpha=None, rslora=False)
    with pytest.raises(ValueError, match="rslora: true, alpha: 8"):
        model.load_lora(str(ref_path))
    model.opts.update(alpha=8.0, rslora=True, layers="cross")
    with pytest.raises(ValueError, match="layers"):
        model.load_lora(str(ref_path))
