// Web UI entry for the Solstice-62M arch (training form + Generate page). Loaded at runtime by the UI server
// (/api/model_archs), so copying this folder into ai-toolkit/extensions/ needs no UI rebuild.
// See ui/src/extensions/README.md for the convention and the imports allowed here.
import type { CustomModelOption, ModelArch } from '@/app/jobs/new/options';
import type { JobConfig } from '@/types';

const KW = 'config.process[0].model.model_kwargs';

const kw = (config: JobConfig): { [key: string]: any } =>
  ((config.config.process[0].model as any).model_kwargs as { [key: string]: any }) || {};

const setKw = (config: JobConfig, setJobConfig: (value: any, key: string) => void, key: string, value: any) => {
  const next = { ...kw(config) };
  if (value === undefined || value === '') delete next[key];
  else next[key] = value;
  setJobConfig(next, KW);
};

const solsticeOptions: CustomModelOption[] = [
  {
    label: 'Solstice release',
    options: [
      { value: 'd62-1211', label: 'd62-1211 (beta)' },
      { value: 'd62-1224', label: 'd62-1224 (1.0)' },
    ],
    getValue: config => kw(config).release || 'd62-1211',
    onChange: (value, config, setJobConfig) => setKw(config, setJobConfig, 'release', value),
    doc: {
      title: 'Solstice release',
      description:
        'Which teacher the LoRA is trained on (train_lora.py --model). A LoRA fits the release it was trained on ' +
        'and that release\'s Turbo students. The model repo must contain the release: a local folder, or ' +
        'model_kwargs.revision for a Hugging Face branch or tag.',
    },
  },
  {
    label: 'LoRA blocks',
    options: [
      { value: 'all+pix', label: 'all+pix (default: every DiT block)' },
      { value: 'all', label: 'all (no 32x32 pixel blocks)' },
      { value: 'outer', label: 'outer (16x16: outlines, shading, palette)' },
      { value: 'core', label: 'core (8x8: shape, proportions, subject)' },
    ],
    getValue: config => kw(config).blocks || 'all+pix',
    onChange: (value, config, setJobConfig) => setKw(config, setJobConfig, 'blocks', value),
    doc: {
      title: 'LoRA blocks',
      description: 'Which DiT blocks get adapters (train_lora.py --blocks). The released LoRAs use all+pix.',
    },
  },
  {
    label: 'LoRA layers',
    options: [
      { value: 'attn+mlp', label: 'attn+mlp (default: every attention and MLP linear)' },
      { value: 'cross', label: 'cross (cross-attention only)' },
      { value: 'cross+pixfull', label: 'cross+pixfull (cross-attention + full 32x32 pixel blocks)' },
    ],
    getValue: config => kw(config).layers || 'attn+mlp',
    onChange: (value, config, setJobConfig) => setKw(config, setJobConfig, 'layers', value),
    doc: {
      title: 'LoRA layers',
      description:
        'Which linears get adapters (train_lora.py --layers). cross+pixfull, with all+pix blocks: cross-attention ' +
        'everywhere plus every linear of the pixel blocks; less drift without the trigger, about a third of the file.',
    },
  },
  {
    label: 'Text encoder',
    options: [
      { value: 'bf16', label: 'T5Gemma bf16 (5.2 GB)' },
      { value: 'fp8', label: 'T5Gemma fp8 (2.6 GB)' },
      { value: 'cpu', label: 'T5Gemma on the CPU (fp32, ~10.5 GB RAM)' },
    ],
    getValue: config => (kw(config).text_device === 'cpu' ? 'cpu' : kw(config).text_encoder_dtype || 'bf16'),
    onChange: (value, config, setJobConfig) => {
      const next = { ...kw(config) };
      delete next.text_device;
      delete next.text_encoder_dtype;
      if (value === 'cpu') {
        next.text_device = 'cpu';
        next.text_encoder_dtype = 'fp32';
      } else if (value === 'fp8') next.text_encoder_dtype = 'fp8';
      setJobConfig(next, KW);
    },
    doc: {
      title: 'Text encoder',
      description:
        'Where and how T5Gemma-2b encodes the captions. fp8 fits small cards; every caption is encoded once and cached.',
    },
  },
  {
    type: 'checkbox',
    label: 'Mirror sprites (swap left/right in captions)',
    getValue: config => kw(config).flip !== false,
    onChange: (value, config, setJobConfig) => setKw(config, setJobConfig, 'flip', value ? undefined : false),
    doc: {
      title: 'Mirror sprites',
      description:
        'Half the sprites are trained mirrored, with left/right swapped in their captions; sprites whose captions ' +
        'mention writing are never mirrored. Leave the dataset Flip X boxes off.',
    },
  },
];

export const AI_TOOLKIT_UI_MODELS: ModelArch[] = [
  {
    name: 'solstice',
    label: 'Solstice-62M (32px pixel art)',
    group: 'image',
    defaults: {
      'config.process[0].model.name_or_path': ['ThalisAI/solstice-62m-pixel-art', ''],
      'config.process[0].model.quantize': [false, false],
      'config.process[0].model.quantize_te': [false, false],
      'config.process[0].model.model_kwargs': [{ release: 'd62-1211', blocks: 'all+pix' }, {}],
      'config.process[0].train.dtype': ['fp32', 'bf16'],
      'config.process[0].train.timestep_type': ['sigmoid', 'sigmoid'],
      'config.process[0].train.content_or_style': ['balanced', 'balanced'],
      'config.process[0].train.optimizer': ['adamw', 'adamw8bit'],
      'config.process[0].train.optimizer_params': [{ weight_decay: 0, betas: [0.9, 0.99] }, { weight_decay: 1e-4 }],
      'config.process[0].train.lr': [2e-4, 1e-4],
      'config.process[0].train.lr_scheduler': ['constant_with_warmup', undefined],
      'config.process[0].train.lr_scheduler_params': [{ num_warmup_steps: 100 }, undefined],
      'config.process[0].train.max_grad_norm': [1.0, 1.0],
      'config.process[0].train.batch_size': [16, 1],
      'config.process[0].train.steps': [1500, 3000],
      'config.process[0].train.gradient_checkpointing': [false, true],
      'config.process[0].train.cache_text_embeddings': [false, false],
      'config.process[0].network.linear': [16, 32],
      'config.process[0].network.linear_alpha': [16, 32],
      'config.process[0].network.conv': [undefined, 16],
      'config.process[0].network.conv_alpha': [undefined, 16],
      'config.process[0].save.dtype': ['fp32', 'bf16'],
      'config.process[0].datasets[x].resolution': [[32], [512, 768, 1024]],
      'config.process[0].datasets[x].caption_dropout_rate': [0.1, 0.05],
      'config.process[0].datasets[x].flip_x': [false, false],
      'config.process[0].sample.sample_steps': [30, 25],
      'config.process[0].sample.guidance_scale': [4, 4],
      'config.process[0].sample.format': ['png', 'jpg'],
      'config.process[0].sample.width': [256, 1024],
      'config.process[0].sample.height': [256, 1024],
    },
    disableSections: ['model.quantize', 'model.quantize_te', 'network.conv', 'train.timestep_type'],
    customModelSelectOptions: solsticeOptions,
    generate: { sizeLocked: true, sample: { width: 256, height: 256, num_inference_steps: 30, guidance_scale: 4 } },
    modelNotes: (
      <div>
        <p>
          Solstice draws 32x32 RGBA sprites in pixel space (no VAE). Datasets are native 32 px PNGs with one .txt
          caption each (scripts/prepare_dataset.py converts a captions.jsonl folder); write captions as plain
          descriptions, the trigger is put in front as &quot;trigger, caption&quot; and the template adds
          &quot;pixel art, 32px, &quot;.
        </p>
        <p>
          Prior preservation: add a second dataset of ordinary captioned sprites and tick Regularization. Validation:
          set model_kwargs.val_dir to a folder of held-out sprites; the loss is logged at every save.
        </p>
        <p>
          Adapter scale: the toolkit keeps alpha at the rank for this arch, so Network Alpha has no effect. Set
          model_kwargs.alpha (scale alpha / rank) or model_kwargs.rslora: true with an alpha (scale alpha /
          sqrt(rank)) in the Advanced (YAML) view. rsLoRA files store alpha x sqrt(rank) as their alpha, so they load
          unchanged everywhere.
        </p>
      </div>
    ),
  },
];
