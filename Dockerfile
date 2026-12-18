FROM pytorch/pytorch:2.6.0-cuda12.6-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# System packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    git vim htop tmux && \
    rm -rf /var/lib/apt/lists/*

# Python packages
RUN pip install --no-cache-dir \
    numpy \
    scipy \
    h5py \
    easydict \
    einops \
    tqdm \
    pyyaml \
    matplotlib \
    tensorboard \
    wandb \
    ipdb

WORKDIR /workspace
