<img src="images/logo.png" alt="Solstice logo: a gold pixel-art sun" width="128" align="right">

# Solstice-62M for ai-toolkit

An [ai-toolkit](https://github.com/ostris/ai-toolkit) extension that adds **Solstice-62M**, a 32x32 pixel-art
diffusion model, as a trainable architecture (`model.arch: "solstice"`). You can train Solstice LoRAs from a YAML config
or from the web UI's job form, and get sample previews and the toolkit's checkpoint saving and resuming. The LoRA files have the same tensors and
metadata as the Solstice repository's own trainer, `train_lora.py`. They load unchanged in `generate.py --lora` and in
the ComfyUI pixel-art nodes.

Links: model and trainer, [ThalisAI/solstice-62m-pixel-art](https://huggingface.co/ThalisAI/solstice-62m-pixel-art) on Hugging Face;
ComfyUI nodes, [thalismind/comfyui-pixel-art-nodes](https://github.com/thalismind/comfyui-pixel-art-nodes).

## What it does

The extension is a native ai-toolkit model (a `BaseModel` subclass). It uses the toolkit's training loop, data loader,
LoRA network, optimizer, sampling and saving. Every Solstice-specific piece comes from the Solstice repository itself:
the extension imports `model.py`, `generate.py`, `solstice_metadata.py` and `train_lora.py` from it. The hooks map onto
the reference trainer like this:

| Reference (`train_lora.py`) | Here |
|---|---|
| 32x32 RGBA in pixel space (`to_x0`): RGB under a binary alpha, no VAE | `encode_images`: the data loader keeps alpha (`load_rgba`), buckets are 32 px, and anything other than a 32x32 sprite is an error |
| Captions as `pixel art, 32px, <trigger>, <caption>`; empty captions stay unconditional | `get_prompt_embeds` and `inject_trigger_into_prompt`. T5Gemma encodings are cached in memory, one per caption |
| `--p-empty 0.1` caption dropout | the dataset's `caption_dropout_rate: 0.1`. A dropped caption stays `""` and gets no trigger |
| `--flip 1`: mirror half the sprites, swapping left and right in the caption, never sprites with writing | `condition_noisy_latents` and the mirrored caption encodings. `noflip.txt` holds the per-file exceptions |
| Self-conditioning on half of each batch, bf16 autocast over fp32 weights | `get_noise_prediction` |
| Loss weights: outline ring and background | `get_loss_target` and `scale_loss` |
| Logit-normal t (`--flow-shift`) | `timestep_type: sigmoid` (`model_kwargs.flow_shift`) |
| `--model d62-1211` / `--model d62-1224` (1.0) | `model_kwargs.release` (the teacher and config come from `train_lora.MODELS`) |
| `--blocks all+pix --layers attn+mlp`, A ~ N(0, 1/in), B = 0 | the LoRA network is filtered to the same 144 layers and A is re-drawn. `--layers cross` and `cross+pixfull` pick the same layers as the trainer |
| `--alpha`, `--rslora` (scale alpha / sqrt(rank)) | `model_kwargs.alpha` / `rslora`: the same adapter scale, the same saved alpha (see Adapter scale) |
| `<module>.A` / `<module>.B`, `solstice_metadata.lora_metadata` | `save_lora` / `load_lora` hooks, with the same metadata keys (`rslora`, `rslora_alpha` included) |
| `--init-lora` warm start | `network.pretrained_lora_path`. The file must have this job's scale, blocks and layers; `init_lora` and `init_lora_hash` go into the metadata |
| `--prior-dir`, `--prior-frac 0.5` | a second dataset with `is_reg: true` (see the differences below) |
| `--val-frac`, `--eval-every`, `val_best.json` | `model_kwargs.val_dir`: `train_lora.fixed_eval` at every save. It writes `solstice_val.jsonl` and `solstice_val_best.json` and logs `solstice/val` |
| Previews: 30 Heun steps, CFG 4 to t = 0.75 | `generate_single_image` runs `generate.sample` and shows an 8x nearest upscale over grey |

## Install

```bash
# 1. ai-toolkit (see its README; Python 3.12, torch for your CUDA)
git clone https://github.com/ostris/ai-toolkit && cd ai-toolkit
python -m venv venv && . venv/bin/activate
pip install torch==2.13.0 torchvision==0.28.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt

# 2. this extension: copy (or symlink) the folder into ai-toolkit/extensions/
cp -r /path/to/solstice-ai-toolkit/extensions/solstice extensions/solstice
```

The model comes from `model.name_or_path`. That is the Hugging Face repo `ThalisAI/solstice-62m-pixel-art`, downloaded
once (code, configs and `pytorch/<release>/teacher.safetensors`), or a local clone of it. The T5Gemma-2b text encoder is
gated on Hugging Face: accept its terms and log in. You can also set `model_kwargs.text_encoder: t5gemma-fp8`, the
ungated pre-quantised copy.

## Docker

A ready image with CUDA 13.2, ai-toolkit (web UI built) and this extension is published to GitHub Container Registry:

```bash
docker run --gpus all -p 8675:8675 -e HF_TOKEN=hf_... -v $PWD/workspace:/workspace \
    ghcr.io/thalismind/solstice-ai-toolkit:latest
```

Then open http://localhost:8675. No model files are in the image: Solstice-62M and the text encoder download from
Hugging Face the first time a job needs them, into `/workspace/cache/huggingface` (mount `/workspace` to keep them).
`HF_TOKEN` is only needed for the gated T5Gemma-2b; with `model_kwargs.text_encoder: t5gemma-fp8` it can be left out.
The host needs an NVIDIA driver with CUDA 13.2 support. Set `PUBLIC_KEY` to start an SSH server inside the container,
and `AI_TOOLKIT_AUTH` to password-protect the UI if the port is reachable from other machines.

The image is built by `.github/workflows/docker.yml` from `docker/Dockerfile`: `latest` and `sha-<commit>` from `main`,
a version tag from each `v*` git tag. ai-toolkit is pinned to a tested commit (`AITK_COMMIT`); build with
`--build-arg APPLY_REG_PATCH=1` to include the reg-batch patch described under Upstreaming.

## Data

You need native 32x32 PNG sprites, each with a `.txt` caption next to it. Write the captions as plain descriptions
without the trigger. A Solstice dataset with `captions.jsonl` converts like this:

```bash
python scripts/prepare_dataset.py my-set/train data/my-set --val-frac 0.10 --seed 0   # -> data/my-set/train + val
python scripts/prepare_dataset.py my-set/prior data/my-set/prior                      # optional prior set
```

`--val-frac` / `--seed` hold out exactly the sprites `train_lora.py --val-frac` / `--seed` would. Records with
`"flip": false` go into `noflip.txt`.

## Train from YAML

`config/examples/solstice_stamp.yaml` is the reference recipe on the 1.0 release (`d62-1224`), with `train_lora.py`'s
defaults: rank 16 (alpha 16), 2500 steps, lr 1e-4, batch 16, 100 warmup steps, plus `all+pix`, a prior set and validation. Edit the paths, then run:

```bash
python run.py config/examples/solstice_stamp.yaml
```

`config/examples/solstice_rslora_d62-1224.yaml` trains on the 1.0 release (`d62-1224`) at rank 128 with rsLoRA.

The LoRA files are written to `output/<name>/<name>_000000250.safetensors` and so on, with the final one at
`output/<name>/<name>.safetensors`. Use them with:

```bash
python generate.py pytorch/<release>/teacher.safetensors --lora output/<name>/<name>.safetensors \
    --prompt "postage stamp, red apple" --output apple.png
```

### model_kwargs

| key | default | meaning |
|---|---|---|
| `release` | `d62-1224` | the teacher to train on, as `train_lora.py --model`: `d62-1211` (beta) or `d62-1224` (1.0). A LoRA fits the release it was trained on |
| `revision` | – | a branch, tag or commit of the Hugging Face repo in `name_or_path` (default: main), for a release that is not on main |
| `checkpoint`, `config` | – | any Solstice teacher file instead (for example one you fine-tuned). The config comes from its metadata or from `config` |
| `solstice_dir` | – | a local Solstice repository folder for the code, instead of `name_or_path` |
| `text_encoder`, `text_encoder_dtype`, `text_device` | `t5gemma`, bf16, training device | `fp8` (2.6 GB) or `text_device: cpu`. `model.quantize_te: true` also means fp8 |
| `blocks`, `layers` | `all+pix`, `attn+mlp` | the same as `train_lora.py --blocks` / `--layers` (`attn+mlp`, `cross` or `cross+pixfull`) |
| `alpha` | the rank | `train_lora.py --alpha`: adapter scale alpha / rank. `network.linear_alpha` has no effect for this arch |
| `rslora` | false | `train_lora.py --rslora`: scale alpha / sqrt(rank). Needs `alpha` |
| `flip` | `true` | mirrored training with side words swapped. Leave the datasets' `flip_x` off |
| `val_dir`, `val_max` | –, 256 | held-out sprites scored at every save (fixed noise, t = 0.1 ... 0.9) |
| `flow_shift`, `precision`, `seed`, `lora_init`, `self_cond` | 1.0, bf16, 0, solstice, true | as in `train_lora.py` |
| `sampler`, `preview_scale`, `preview_background` | heun, 8, grey | previews (`transparent` keeps RGBA when `sample.format: png`) |
| `resume_metadata` | true | also writes the `training_info` key, so a stopped job resumes at its step |

### Adapter scale and rsLoRA

The toolkit saves this arch's LoRAs in the peft layout, which pins alpha to the rank, so `network.linear_alpha` is
ignored. The extension sets the scale itself, the same way `train_lora.py` does:

- Plain LoRA: scale `alpha / rank`, with `model_kwargs.alpha` defaulting to the rank (scale 1).
- rsLoRA (`model_kwargs.rslora: true`, rank-stabilised LoRA, Kalajdzievski 2023): scale `alpha / sqrt(rank)`, which keeps the
  size of the update steadier as the rank grows. `alpha` is required. The file stores `alpha * sqrt(rank)` as its
  `alpha` and `ss_network_alpha`, so every loader's `alpha / rank` gives the trained scale with no code change.
  `rslora: "true"` and `rslora_alpha` (the alpha you set) record the choice.

```yaml
      network:
        type: lora
        linear: 128
        linear_alpha: 128      # ignored for Solstice; the scale comes from model_kwargs
      model:
        model_kwargs:
          rslora: true
          alpha: 4             # scale 4 / sqrt(128); the file's alpha is 4 * sqrt(128) = 45.25
```

A file from either trainer continues in the other: with `network.pretrained_lora_path`, the job's `alpha` and `rslora`
must give the file's scale, or the job stops with the settings to use.

## Train from the web UI

The UI loads `extensions/solstice/ui.tsx` at runtime, so you don't need to rebuild it or patch `options.ts`.

1. `cd ui && npm install && npm run build_and_start`. Keep the UI on localhost, or set `AI_TOOLKIT_AUTH`.
2. New Job, then Model Architecture: **Solstice-62M (32px pixel art)**. Choosing it fills in the recipe defaults: release
   d62-1224, rank 16, 2500 steps, lr 1e-4, batch 16, AdamW (0.9, 0.99) with no weight decay, constant lr with 100 warmup steps, fp32, resolution
   32, caption dropout 0.1, 30-step previews at CFG 4 saved as PNG.
3. Set the trigger word and the dataset folder. For prior preservation, add a second dataset and tick
   *Regularization*. Use the *Solstice release*, *LoRA blocks*, *LoRA layers*, *Text encoder* and *Mirror sprites*
   selects for the main options.
4. For validation, open the Advanced (YAML) view and add `val_dir` under `model.model_kwargs`. Set `alpha` and
   `rslora` there too; the form's Network Alpha field has no effect for Solstice.

The UI's resolution checkboxes start at 256. The arch default sets `[32]`, and ticking a larger value still trains
the sprites at 32x32, because the toolkit never upscales.

## Differences from train_lora.py

- **Prior batches alternate.** ai-toolkit trains a whole regularisation batch every other step instead of mixing
  50/50 inside each batch. 2500 steps are 1250 training batches of 16, the same 20,000 training sprites. It only
  expresses `--prior-frac 0.5`. Other shares need `reg_weight` or a different batch size.
- **Sampling order.** The data loader shuffles epochs instead of drawing with replacement. Timesteps, noise and A are
  drawn from other RNG streams, so a run is not bit-identical to the reference.
- AdamW `eps` is fixed at 1e-6 by the toolkit (`train_lora.py`: 1e-8).
- `cache_text_embeddings: true` is not recommended. The toolkit's cached dropout embedding is "trigger" instead of
  the empty prompt, and the model already caches encodings in memory.
- Trigger-only captions (empty `.txt`) are treated as dropped captions.
- No `torch.compile` (`train_lora.py --compile`). The model is small, and the toolkit's compile option is untested
  with it. Compiling changes speed only, not the LoRA file.
- `lr_scheduler: cosine` decays to 0; `train_lora.py --cosine` decays to 0.1x the lr.
- A warm start counts its steps from 0, so `train_steps` is the continuation's steps (`train_lora.py --init-lora`
  counts from the parent's step).
- Not ported: double-ended sliders (`--neg-dir`), tileset batches (`--set-batch`, `--consistency`), non-zero B init
  (`--init-b`, `--init-compensate`). Train those with `train_lora.py`.
- After training, `train_lora.py scan` (validation loss per strength, untriggered leak) and `train_lora.py leak`
  (base drift) work on the extension's files unchanged.

## Tests

```bash
AITK_DIR=/path/to/ai-toolkit SOLSTICE_DIR=/path/to/solstice-62m-pixel-art \
    /path/to/ai-toolkit/venv/bin/python -m pytest tests -q
```

The tests run on the CPU. They include a check that an adapter saved by the extension (plain and rsLoRA, several
ranks) merges through `generate.py`'s `merge_lora` with the scale it trained at, to the same weights as
`train_lora.py`'s file for the same A and B, and that the LoRA layers match `train_lora.py` for each `--blocks` /
`--layers` choice.

`scripts/compare_sheet.py` draws reference and ai-toolkit LoRAs side by side through `generate.py`'s own LoRA merge.
Run it from a Solstice repository folder.

## Results

`results/` holds a check that a LoRA trained here matches the reference trainer: `compare_final_s42-43.png` (base,
reference LoRA and ai-toolkit LoRA, with and without the trigger, two seeds), `aitk_previews_0_1500.png` (training
previews at steps 0 and 1500) and the held-out validation and drift scans as `.jsonl` (`val_*` per save, `scan_*` per
LoRA strength).

## License

Apache-2.0, the same as Solstice-62M. See `LICENSE`.

## Upstreaming

No change to ai-toolkit is needed: the arch registers through `AI_TOOLKIT_MODELS` in `extensions/solstice/__init__.py`, and the UI entry through `ui.tsx`. An upstream PR to `extensions_built_in/diffusion_models/solstice` would need these changes:

- Vendor the model code instead of importing it from the Solstice repository: `model.py`, plus the few helpers used from
  `generate.py`, `train_lora.py` and `solstice_metadata.py` (all Apache-2.0).
- Add small toolkit hooks for the three things the extension works around:
  - a way for a model to read the training config, which the extension now finds by walking the caller's stack;
  - a model-defined validation loss, because the built-in `validation_config` loads RGB and uses plain MSE;
  - a dropout caption that skips trigger injection in the text-embedding cache.
- Optionally fix the reg-batch alternation, `patches/aitk-reg-alternation-per-microbatch.patch`. Before the fix, every micro-batch of a step is the same kind. With the fix, `batch_size: 8` and `gradient_accumulation: 2` mix one training batch and one prior batch into each optimizer step, which is train_lora.py's `--prior-frac 0.5` exactly.
- Make AdamW `eps` configurable (now fixed at 1e-6), and offer 32 in the UI's resolution list.
