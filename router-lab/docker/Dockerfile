# The image Router Lab's GPU jobs run: the official LlamaFactory image plus a torch built for
# CUDA 12.8. RTX 50xx GPUs (Blackwell, sm_120) need it, and the official image predates them:
# its torch 2.6 for CUDA 12.4 stops at sm_90 ("no kernel image is available for execution on the
# device"). LlamaFactory refuses torch 2.9 for Qwen3.5 (its vision patch embed's Conv3D), so the
# version is 2.10. flash-linear-attention is the fast path for Qwen3.5's linear-attention layers.
#
# The base is pinned by digest: hiyouga/llamafactory as of 2026-11-28 (LlamaFactory 0.9.6.dev0,
# installed from /app; the image carries no git revision, so the digest is the pin). The result
# checks as torch 2.10.0+cu128, transformers 5.17.0, flash-linear-attention 0.6.0.
#
#   docker build -t llamafactory:router-lab router-lab/docker
ARG BASE_IMAGE=hiyouga/llamafactory@sha256:de80966f4c8282bc286f778d52e26a1af1b9c5c6f3461a73b3c9f4450e1dde7a
FROM ${BASE_IMAGE}
ENV PIP_ROOT_USER_ACTION=ignore
RUN pip install --no-cache-dir torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128 \
 && pip install --no-cache-dir flash-linear-attention==0.6.0
