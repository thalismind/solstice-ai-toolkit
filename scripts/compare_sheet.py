"""Side-by-side sheet of LoRAs through generate.py's own loader (generate.TorchBackend -> merge_lora), same prompts and
seeds: the check that a LoRA trained in ai-toolkit loads and draws like one from train_lora.py.

    cd /path/to/solstice-62m   # generate.py and model.py are imported from the working folder
    python /path/to/compare_sheet.py --checkpoint pytorch/d62-1211/teacher.safetensors --trigger "postage stamp" \
        --prompts prompts.txt --lora reference=runs/stamp/lora.safetensors --lora ai-toolkit=output/x/x.safetensors \
        --seeds 42 43 --out sheet.png

Rows, per seed: the base model, then each LoRA with the trigger, then each LoRA without it (drift). Teacher sampling
(30 Heun steps, CFG 4), the noise generate.py draws for each seed; all prompts of a row are sampled as one batch
(batched bf16 kernels can flip a few pixels against batch-1 generate.py runs).
"""

import argparse
import sys
import textwrap
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path.cwd()))
import generate as G  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--lora", action="append", required=True, help="LABEL=path.safetensors (repeatable)")
    p.add_argument("--prompts", required=True, help="one caption per line, without the trigger")
    p.add_argument("--trigger", default="")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--sampler", default="heun")
    p.add_argument("--cfg", type=float, default=4.0)
    p.add_argument("--out", required=True)
    p.add_argument("--text-device", default="", help="run T5Gemma here (e.g. cpu, fp32) to keep it off a busy GPU")
    p.add_argument("--save-dir", default="", help="also save every sprite (row_col.png)")
    a = p.parse_args()
    dev = G.resolve_device("auto")
    prompts = [l.strip() for l in open(a.prompts) if l.strip() and not l.startswith("#")]
    loras = [s.split("=", 1) for s in a.lora]
    enc = G.TextEncoder(G.TEXT_ENCODER, torch.device(a.text_device) if a.text_device else dev)

    def encode(text):
        return tuple(tuple(x.to(dev) for x in part) for part in enc.encode(text))

    with_trig = {q: encode(f"{a.trigger}, {q}" if a.trigger else q) for q in prompts}
    plain = {q: encode(q) for q in prompts}
    del enc
    torch.cuda.empty_cache()

    def sample_rows(backend, conds, seed):
        """generate.sample for all prompts at once: row i starts from the noise generate.py draws for `seed`, the
        same update rule (Heun, CFG on t <= 0.75, self-conditioning on the guided x0 estimate)."""
        cond = tuple(torch.cat([conds[q][0][k] for q in prompts]) for k in range(3))
        uncond = tuple(torch.cat([conds[q][1][k] for q in prompts]) for k in range(3))
        noise = torch.randn((1, 4, 32, 32), generator=torch.Generator(device=dev).manual_seed(seed), device=dev)
        x = noise.expand(len(prompts), -1, -1, -1).clone()
        state = {"sc": None}

        def velocity(x, t):
            c = backend.call(x, t, cond, a.cfg, state["sc"])
            v = c if t > 0.75 + 1e-5 else (lambda u: u + a.cfg * (c - u))(backend.call(x, t, uncond, a.cfg, state["sc"]))
            state["sc"] = (x - t * v).clamp(-1, 1)
            return v

        ts = torch.linspace(1, 0, a.steps + 1).tolist()
        with torch.inference_mode():
            for i, (t0, t1) in enumerate(zip(ts, ts[1:])):
                v = velocity(x, t0)
                if a.sampler == "heun" and i < a.steps - 1:
                    v = 0.5 * (v + velocity(x + (t1 - t0) * v, t1))
                x = x + (t1 - t0) * v
        return G.to_images(x)

    def draw(lora, conds):
        backend = G.TorchBackend(a.checkpoint, dev, lora, a.strength)   # merge_lora: generate.py's LoRA path
        out = {seed: sample_rows(backend, conds, seed) for seed in a.seeds}
        del backend
        torch.cuda.empty_cache()
        return out

    rows = [("base", draw(None, plain))]
    for label, path in loras:
        rows.append((f"{label} x{a.strength:g}\n+ trigger", draw(path, with_trig)))
    for label, path in loras:
        rows.append((f"{label} x{a.strength:g}\nNO trigger", draw(path, plain)))

    z, gap, lw, head = 3, 6, 170, 70
    cw = 32 * z + gap
    flat = [(f"{lab}\nseed {s}", cells[s]) for s in a.seeds for lab, cells in rows]
    W, H = lw + len(prompts) * cw + 10, head + len(flat) * cw + 10
    im = Image.new("RGB", (W, H), (27, 32, 48))
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 11)
    except OSError:
        font = ImageFont.load_default()
    for i, q in enumerate(prompts):
        d.multiline_text((lw + i * cw, 4), "\n".join(textwrap.wrap(q, 16)[:5]), fill=(230, 232, 240), font=font)
    save = Path(a.save_dir) if a.save_dir else None
    if save:
        save.mkdir(parents=True, exist_ok=True)
    for r, (label, cells) in enumerate(flat):
        y = head + r * cw
        d.multiline_text((8, y + 30), label, fill=(230, 232, 240), font=font)
        for c, sprite in enumerate(cells):
            tile = Image.new("RGBA", (32, 32), (180, 180, 190, 255))
            tile.alpha_composite(sprite)
            im.paste(tile.convert("RGB").resize((32 * z, 32 * z), Image.NEAREST), (lw + c * cw, y))
            if save:
                sprite.save(save / f"r{r:02d}_c{c:02d}.png")
    im.save(a.out)
    print("saved", a.out, im.size)


if __name__ == "__main__":
    main()
