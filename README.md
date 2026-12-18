# GAL: Generalization-Aware Learning for Partially Relevant Video Retrieval

Official PyTorch implementation of **GAL** for **generalizable Partially
Relevant Video Retrieval (PRVR)**.

## Requirements

```bash
# Docker (recommended)
docker build -t gal . && docker run --gpus all -it -v /path/to/dataset:/workspace/dataset gal
# or
pip install -r requirements.txt   # PyTorch >= 2.x, CUDA
```

## Data preparation

GAL uses the **same CLIP features and layout as GMMFormer v2**. Follow its
[data instructions](https://github.com/huangmozhi9527/GMMFormer_v2) and arrange
the four domains as:

```
<DATA_ROOT>/{tvr, activitynet, charades, qvhighlights}/{FeatureData, TextData, *.json}
```

## Training

Leave-one-out: three domains are sources, the fourth is the unseen target.
All final hyperparameters are the config defaults (`src/Configs/msdg.py`).

```bash
GPU=0 SEED=9527 DATA_ROOT=/path/to/dataset TARGET=act bash experiments/train.sh
# or all four targets: TARGETS="tvr act cha qvh"
```

## Pretrained checkpoints

Pretrained GAL checkpoints for all four leave-one-out targets (seed 9527) are
available here:

**[Download (Google Drive)](https://drive.google.com/file/d/13b3PnUxIaeu0oIFWF7E6KysTemNvQkcJ/view?usp=sharing)**

The archive extracts to one `best_combined.ckpt` per leave-one-out target
(folder named `GAL_<target>_s9527`, under its source combination):

```
GAL_checkpoints/results/
  msdg_activitynet_charades_qvhighlights/GAL_tvr_s9527/best_combined.ckpt
  msdg_tvr_charades_qvhighlights/GAL_act_s9527/best_combined.ckpt
  msdg_tvr_activitynet_qvhighlights/GAL_cha_s9527/best_combined.ckpt
  msdg_tvr_activitynet_charades/GAL_qvh_s9527/best_combined.ckpt
```

Each checkpoint holds only the model weights and its config (optimizer state is
stripped); load it directly with the evaluation command below.

## Evaluation

```bash
GPU=0 TARGET=act DATA_ROOT=/path/to/dataset \
    CKPT=/path/to/best_combined.ckpt bash experiments/eval.sh
```

Prints per-source, source-combined-pool, and unseen-target SumR. Released
checkpoint (ActivityNet target, seed 9527): unseen SumR **188.9**.

## Citation

```bibtex
@inproceedings{jun2026gal,
  title     = {Towards Generalizable Partially Relevant Video Retrieval},
  author    = {Jun, Woojin and Cho, Cheol-Ho and Jung, MinSeok and Lee, Subeen and Heo, Jae-Pil},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  note      = {To appear}
}
```

## Acknowledgements

Built on [GMMFormer v2](https://github.com/huangmozhi9527/GMMFormer_v2) /
[GMMFormer](https://github.com/huangmozhi9527/GMMFormer). 
