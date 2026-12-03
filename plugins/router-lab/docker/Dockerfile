# The image Router Lab's GPU jobs run: the official LlamaFactory image plus a torch built for
# CUDA 12.8. RTX 50xx GPUs (Blackwell, sm_120) need it, and the official image predates them:
# its torch 2.6 for CUDA 12.4 stops at sm_90 ("no kernel image is available for execution on the
# device"). LlamaFactory refuses torch 2.9 for Qwen3.5 (its vision patch embed's Conv3D), so the
# version is 2.10. flash-linear-attention is the fast path for Qwen3.5's linear-attention layers.
#
#   docker build -t llamafactory:router-lab plugins/router-lab/docker
ARG BASE_IMAGE=hiyouga/llamafactory:latest
FROM ${BASE_IMAGE}
ENV PIP_ROOT_USER_ACTION=ignore
RUN pip install --no-cache-dir torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128 \
 && pip install --no-cache-dir flash-linear-attention
