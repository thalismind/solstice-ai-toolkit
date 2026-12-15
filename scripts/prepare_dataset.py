"""Turn a Solstice LoRA dataset (32x32 PNGs with captions.jsonl or .txt sidecars) into ai-toolkit dataset folders.

ai-toolkit reads one <name>.txt caption per image. This writes them, copies the PNGs, and lists sprites whose
captions.jsonl record says "flip": false in noflip.txt (the Solstice extension never mirrors those). With --val-frac
it also holds out the same sprites train_lora.py --val-frac / --seed would (sorted file names, a numpy permutation
drawn with the seed, max(8, round(n * frac)) sprites), so the extension's validation loss (model_kwargs.val_dir)
scores exactly the sprites the reference trainer held out.

    python prepare_dataset.py data/stamp/train out/stamp --val-frac 0.10 --seed 0    # -> out/stamp/train, out/stamp/val
    python prepare_dataset.py data/stamp/prior out/stamp/prior                      # no split: one folder

Only the standard library and numpy; the source folder is never modified.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def read_captions(folder):
    """{file: (caption, flip)} for every PNG, from captions.jsonl or <name>.txt (train_lora.read_folder's rules)."""
    folder = Path(folder)
    records = {}
    if (folder / "captions.jsonl").exists():
        for line in open(folder / "captions.jsonl"):
            if line.strip():
                r = json.loads(line)
                records[r["file"]] = (r["caption"].strip(), bool(r.get("flip", True)))
    out = {}
    for p in sorted(folder.glob("*.png")):
        if p.name in records:
            out[p.name] = records[p.name]
        elif p.with_suffix(".txt").exists():
            out[p.name] = (p.with_suffix(".txt").read_text().strip(), True)
        else:
            raise SystemExit(f"{p}: no caption (captions.jsonl or {p.with_suffix('.txt').name})")
    if not out:
        raise SystemExit(f"{folder}: no .png files")
    return out


def split(files, val_frac, seed):
    """train_lora.split_val for --val-frac: (train names, val names)."""
    n = len(files)
    if val_frac <= 0:
        return list(files), []
    perm = np.random.default_rng(seed).permutation(n)
    val_idx = np.sort(perm[:max(8, int(round(n * val_frac)))])
    val = [files[i] for i in val_idx]
    keep = set(val)
    return [f for f in files if f not in keep], val


def write(src, dst, names, caps):
    dst.mkdir(parents=True, exist_ok=True)
    noflip = []
    for name in names:
        caption, flip = caps[name]
        shutil.copy2(src / name, dst / name)
        (dst / name).with_suffix(".txt").write_text(caption + "\n")
        if not flip:
            noflip.append(name)
    if noflip:
        (dst / "noflip.txt").write_text("".join(n + "\n" for n in noflip))
    return len(names), len(noflip)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", type=Path, help="Solstice dataset folder")
    p.add_argument("out", type=Path, help="output folder (with --val-frac: <out>/train and <out>/val)")
    p.add_argument("--val-frac", type=float, default=0.0, help="hold out this share, as train_lora.py --val-frac")
    p.add_argument("--seed", type=int, default=0, help="train_lora.py --seed of the run to match")
    a = p.parse_args(argv)
    if a.out.resolve() == a.src.resolve():
        raise SystemExit("write to a new folder, not the source")
    caps = read_captions(a.src)
    files = sorted(caps)
    train, val = split(files, a.val_frac, a.seed)
    if val:
        n, nf = write(a.src, a.out / "train", train, caps)
        m, mf = write(a.src, a.out / "val", val, caps)
        print(f"{n} training sprites -> {a.out / 'train'} ({nf} in noflip.txt); {m} held out -> {a.out / 'val'} "
              f"({mf} in noflip.txt)")
    else:
        n, nf = write(a.src, a.out, train, caps)
        print(f"{n} sprites -> {a.out} ({nf} in noflip.txt)")


if __name__ == "__main__":
    main()
