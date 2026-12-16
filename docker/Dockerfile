# ai-toolkit + the Solstice-62M extension on CUDA 13.2. Built by .github/workflows/docker.yml and pushed to
# ghcr.io/thalismind/solstice-ai-toolkit. Follows ai-toolkit's own docker/Dockerfile, with the CUDA 13.2 base and the
# cu132 builds of the same torch release. No model files are baked in: Solstice-62M and its text encoder download from
# Hugging Face the first time a job needs them (set HF_TOKEN for the gated T5Gemma-2b, or use text_encoder: t5gemma-fp8).
# Host requirement: an NVIDIA driver that supports CUDA 13.2.
FROM nvidia/cuda:13.2.1-runtime-ubuntu24.04

ARG AITK_REPO=https://github.com/ostris/ai-toolkit.git
# ai-toolkit main on 2026-12-15; bump deliberately and re-run the smoke test
ARG AITK_COMMIT=012d09f68c139275d40f347c97ecabcd4770ce6d
# 1 = apply patches/aitk-reg-alternation-per-microbatch.patch (exact 50/50 prior mixing with gradient_accumulation: 2)
ARG APPLY_REG_PATCH=0

ENV DEBIAN_FRONTEND=noninteractive \
    TORCH_CUDA_ARCH_LIST="8.0 8.6 8.9 9.0 10.0 12.0" \
    PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    HF_HOME=/workspace/cache/huggingface

RUN apt-get update && apt-get install --no-install-recommends -y \
        git curl ca-certificates build-essential cmake wget python3.12 python3-pip python3-dev python3-setuptools \
        python3-wheel python3-venv ffmpeg tmux htop nvtop python3-opencv openssh-client openssh-server openssl rsync unzip \
    && curl -fsSL https://deb.nodesource.com/setup_24.x | bash - \
    && apt-get install --no-install-recommends -y nodejs \
    && apt-get clean && rm -rf /var/lib/apt/lists/* \
    && ln -s /usr/bin/python3 /usr/bin/python

# torch first (largest layer, changes least). Same release as upstream's 2.13.0/0.28.0/2.11.x, built for CUDA 13.2.
RUN pip install torch==2.13.0+cu132 torchvision==0.28.0+cu132 torchaudio==2.11.1+cu132 \
        --index-url https://download.pytorch.org/whl/cu132

# ai-toolkit source at a pinned commit, then its Python and Node dependencies
RUN git clone "$AITK_REPO" /app/ai-toolkit && cd /app/ai-toolkit && git checkout "$AITK_COMMIT" && rm -rf .git
WORKDIR /app/ai-toolkit
RUN pip install -r requirements.txt && pip install setuptools==69.5.1
# optional accelerators used by some other architectures (cu132 / torch 2.13 builds of upstream's versions)
RUN pip install -U torchcodec==0.15.0 \
        natten==0.21.7+torch2130cu132 --find-links https://whl.natten.org \
        https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.47/flash_attn-2.8.3+cu132torch2.13-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl \
    && pip install flash-linear-attention==0.5.2 \
    && python -c "import torch, flash_attn, natten; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'flash_attn', flash_attn.__version__, 'natten', natten.__version__)"
RUN cd ui && npm ci && npm run update_db && npm run build

# the Solstice extension (the UI loads extensions/solstice/ui.tsx at runtime; no UI rebuild needed)
COPY extensions/solstice /app/ai-toolkit/extensions/solstice
COPY config/examples /app/ai-toolkit/config/examples
COPY scripts /app/solstice-ai-toolkit/scripts
COPY patches /app/solstice-ai-toolkit/patches
RUN if [ "$APPLY_REG_PATCH" = "1" ]; then cd /app/ai-toolkit && patch -p1 < /app/solstice-ai-toolkit/patches/aitk-reg-alternation-per-microbatch.patch; fi \
    && python -c "import extensions.solstice as s; print('solstice extension OK:', [m.arch for m in s.AI_TOOLKIT_MODELS])"

EXPOSE 8675
WORKDIR /
RUN cp /app/ai-toolkit/docker/start.sh /start.sh && chmod +x /start.sh
CMD ["/start.sh"]
