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
