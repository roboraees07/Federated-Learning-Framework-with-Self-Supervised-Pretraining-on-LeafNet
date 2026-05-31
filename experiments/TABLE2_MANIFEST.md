# Table II (Retina layout) → LeafNetBinary5 run mapping

Each **row** in the paper’s Table II maps to **four** fine-tuning jobs (columns **Central**, **Split‑1**, **Split‑2**, **Split‑3**).

| Paper row | `run_paper_table2_leafnet_full.sh` stage | Output dirs (`paper_runs/`) |
|-----------|--------------------------------------------|-------------------------------|
| None (scratch), 1000 FL rounds | `scratch` | `scratch_ft_central`, `scratch_ft_paper_split_1`, … |
| MAE ImageNet init, 100 rounds | `imagenet_mae` | `imagenet_mae_ft_*` |
| BEiT ImageNet init, 100 rounds | `imagenet_beit` | `imagenet_beit_ft_*` |
| Fed‑MAE (distributed SSL + FT) | `mae_pre` then `mae_ft` | `mae_pre_*`, `mae_ft_*` |
| Fed‑BEiT | `beit_pre` then `beit_ft` (needs `BEIT_VAE_WEIGHTS`) | `beit_pre_*`, `beit_ft_*` |
| Supervised ViT ImageNet | `imagenet_supervised` (ViT-B/16 timm ImageNet-1k → `.pth` via `export_timm_supervised_vit_checkpoint.py`; finetune uses `--cls_token`) | `imagenet_supervised_ft_*` |

**Splits**

- `central` — pooled `central/train.csv`
- `paper_split_{1,2,3}` — Dirichlet α = 100, 1.0, 0.5 (`paper_dirichlet_leafnet_splits.py`)

**Parse results**

```bash
python3 "/home/mehak/Mehak Thesis/LeafNet Comparison with Paper/parse_paper_logs.py" \
  "/home/mehak/Mehak Thesis/LeafNet Comparison with Paper/paper_runs"
```
