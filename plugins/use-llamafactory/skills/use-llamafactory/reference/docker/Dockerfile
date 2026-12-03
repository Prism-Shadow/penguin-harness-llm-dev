# The official LlamaFactory image plus a torch built for CUDA 12.8, for GPUs the official image
# predates: RTX 50xx and other Blackwell cards (compute capability 12.x, sm_120). The official
# image's torch 2.6 for CUDA 12.4 stops at sm_90 and fails there with "no kernel image is
# available for execution on the device". LlamaFactory refuses torch 2.9 for Qwen3.5 (its vision
# patch embedding's Conv3D), so the version is 2.10. flash-linear-attention is the fast path for
# the linear-attention layers of Qwen3.5 and similar models.
#
# Checked on 2026-11-28 with hiyouga/llamafactory:latest
# (sha256:de80966f4c8282bc286f778d52e26a1af1b9c5c6f3461a73b3c9f4450e1dde7a, LlamaFactory
# 0.9.6.dev0) on RTX 5090s: bf16 training, prediction and `llamafactory-cli api`.
#
#   docker build -t llamafactory:cu128 <this directory>
#
# The build downloads about 4 GB of wheels and takes a few minutes; the image is about 13 GB.
ARG BASE_IMAGE=hiyouga/llamafactory:latest
FROM ${BASE_IMAGE}
ENV PIP_ROOT_USER_ACTION=ignore
RUN pip install --no-cache-dir torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 --index-url https://download.pytorch.org/whl/cu128 \
 && pip install --no-cache-dir flash-linear-attention
