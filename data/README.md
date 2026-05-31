# Dataset setup — LeafNetBinary5

Experiments use **LeafNetBinary5**: binary healthy vs. diseased classification over the **five most frequent plant species** (coffee, maize, tomato, cassava, grape), with **5 federated clients**.

## Expected layout

Place (or symlink) the dataset at:

```text
data/LeafNetBinary5/
├── labels.csv
├── train.csv
├── test.csv
├── central/
│   └── train.csv
├── 5_clients/
│   ├── paper_split_1/   # client_1.csv … client_5.csv
│   ├── paper_split_2/
│   └── paper_split_3/
└── images/              # image files referenced by CSV paths
```

## Build Dirichlet splits

If `5_clients/paper_split_*` are missing, run from the repo root:

```bash
python3 experiments/paper_dirichlet_leafnet_splits.py \
  --data_root "$(pwd)/data/LeafNetBinary5"
```

This uses `scripts/data_split.py` (Dirichlet α ∈ {100, 1.0, 0.5}).

## Obtaining LeafNet

1. Obtain the [LeafNet](https://github.com/quocanh1892/LeafNet) dataset following the authors’ instructions.
2. Run your project’s LeafNetBinary5 preparation script (from your thesis workspace) to produce CSV splits and cropped images, **or** copy an existing prepared `LeafNetBinary5` folder from your training machine.

> **Note:** Raw images are **not** included in this Git repository (size and licensing). Reviewers can reproduce splits from `labels.csv` + `central/train.csv` once images are available.

## ImageNet / BEiT assets (optional)

| Asset | Location | How to obtain |
|-------|----------|----------------|
| ImageNet MAE / BEiT init | `experiments/paper_checkpoints/` | `bash experiments/run_paper_table2_leafnet_full.sh download_weights` |
| Supervised ViT-B/16 | `experiments/paper_checkpoints/vit_imagenet_supervised_base.pth` | Created by `export_timm_supervised_vit_checkpoint.py` on first `imagenet_supervised` run |
| DALL·E VAE (Fed-BEiT only) | `data/tokenizer_weight/` | `bash experiments/download_beit_vae_weights.sh data/tokenizer_weight` |

Fed-BEiT is optional and not required for the reported Table II results in this submission.
