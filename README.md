# Federated Self-Supervised Learning for Leaf Disease Classification on LeafNet

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](requirements.txt)

**Official repository** for the Ozyegin University deep learning project:

> *A Federated Learning Framework with Self-Supervised Pretraining for Label-Efficient Leaf Disease Classification*  
> **Mehak Arshid** and **Muhammad Raees Azam** — Department of Computer Science, Ozyegin University

We adapt the **Fed-MAE** federated self-supervised pipeline ([Yan et al., 2023](https://arxiv.org/abs/2205.08576); [SSL-FL](https://github.com/rui-yan/SSL-FL)) to **LeafNetBinary5** (binary healthy vs. diseased leaves, top-5 plant species, **5 clients**) and compare scratch training, ImageNet initializations (supervised ViT, MAE, BEiT), and full **federated MAE pretraining + fine-tuning**.

---

## Figures (from the project report)

The same visuals appear in [`docs/report/DeepLearningProjectReport.tex`](docs/report/DeepLearningProjectReport.tex). Raster exports for GitHub live under [`docs/images/`](docs/images/).

### Federated SSL pipeline (MAE pretrain + federated finetune)

<p align="center">
  <img src="docs/images/federated_learning_overview.png" alt="Federated self-supervised learning framework on LeafNetBinary5" width="92%"/>
</p>
<p align="center"><em>Figure 1 — Overview of federated MAE pre-training and federated fine-tuning on five clients (report §3).</em></p>

### Dirichlet split-3 client composition (α = 0.5)

<p align="center">
  <img src="docs/images/split3_client_composition.png" alt="Stacked bar chart of healthy vs diseased samples per client for split 3" width="78%"/>
</p>
<p align="center"><em>Figure 2 — Class imbalance across clients under the most heterogeneous partition (report Fig. <code>fig:stack_split3</code>).</em></p>

### Accuracy vs. heterogeneity

<p align="center">
  <img src="docs/images/accuracy_vs_heterogeneity.png" alt="Line plot of test accuracy for Central and three Dirichlet splits" width="88%"/>
</p>
<p align="center"><em>Figure 3 — Split-wise test accuracy; Fed-MAE stays stable as heterogeneity increases (report Fig. <code>fig:acc_trend</code>).</em></p>

### Per-class recall on hard splits

<p align="center">
  <img src="docs/images/per_class_recall_splits.png" alt="Grouped bar chart of per-class recall for scratch vs Fed-MAE on splits 2 and 3" width="88%"/>
</p>
<p align="center"><em>Figure 4 — Class-wise recall on splits 2 and 3; Fed-MAE balances healthy vs. diseased classes (report Fig. <code>fig:recall_bar</code>).</em></p>

> **Regenerate plots:** `python3 scripts/export_report_figures.py` (matplotlib versions of the PGFPlots figures in the report).

---

## Highlights

- **ViT-B/16** backbone with **FedAvg** (1 local epoch, 5 clients)
- **Dirichlet non-IID splits** (α ∈ {100, 1.0, 0.5}) aligned with the SSL-FL paper
- **Table II–style benchmark** on LeafNet: centralized + three heterogeneous splits
- **Fed-MAE** reaches **~99.1%** test accuracy (central) and **~98.2–98.6%** under heterogeneity
- Training logs and parsed metrics included; large checkpoints stay local (see [Reproducibility](#reproducibility))

---

## Results (global test accuracy %)

| Pre-training | Central | Split-1 (α=100) | Split-2 (α=1.0) | Split-3 (α=0.5) |
|--------------|---------|-----------------|-----------------|-----------------|
| Scratch (1000 FL rounds) | 95.84 | 91.73 | 88.25 | 88.77 |
| ImageNet supervised ViT-B/16 | 99.53 | 99.55 | 99.46 | 99.47 |
| ImageNet MAE | 99.03 | 97.98 | 94.19 | 95.34 |
| ImageNet BEiT | 97.37 | 89.91 | 78.78 | 80.64 |
| **Fed-MAE** (federated SSL + FT) | **99.07** | **98.57** | **98.23** | **98.30** |

Fed-BEiT is implemented but **out of scope** for this submission. See [`experiments/RESULTS_TABLE.md`](experiments/RESULTS_TABLE.md).

Refresh from logs:

```bash
python3 experiments/parse_paper_logs.py experiments/paper_runs
```

---

## Repository structure

```text
federated-leafnet-ssl/
├── README.md
├── LICENSE
├── requirements.txt
├── CITATION.cff
├── docs/
│   ├── README.md
│   ├── images/                 # Report figures (PNG) for README & GitHub
│   └── report/                 # LaTeX source + federated_learning_overview.png
├── data/
│   └── README.md               # LeafNetBinary5 layout (data not in git)
├── scripts/
│   └── data_split.py           # Dirichlet partitioning (from SSL-FL)
├── src/ssl_fl/
│   ├── fed_mae/                # Federated MAE pretrain & finetune
│   ├── fed_beit/               # Federated BEiT (optional)
│   └── util/                   # Data loaders, FedAvg, augmentations
└── experiments/
    ├── run_paper_table2_leafnet_full.sh   # Main experiment driver
    ├── paper_dirichlet_leafnet_splits.py
    ├── parse_paper_logs.py
    ├── compute_classwise_metrics.py
    ├── RESULTS_TABLE.md
    ├── TABLE2_MANIFEST.md
    └── paper_runs/             # Training logs (log.txt per run)
```

---

## Quick start

### 1. Clone and environment

```bash
git clone https://github.com/roboraees07/Federated-Learning-Framework-with-Self-Supervised-Pretraining-on-LeafNet.git
cd Federated-Learning-Framework-with-Self-Supervised-Pretraining-on-LeafNet

conda create -n leafnet-fl python=3.10 -y
conda activate leafnet-fl
pip install -r requirements.txt
# Install PyTorch with CUDA: https://pytorch.org/get-started/locally/
```

### 2. Dataset

Prepare **LeafNetBinary5** under `data/LeafNetBinary5/` — see [`data/README.md`](data/README.md).

Generate paper splits if needed:

```bash
python3 experiments/paper_dirichlet_leafnet_splits.py
```

### 3. Run experiments (single GPU)

```bash
export CUDA_VISIBLE_DEVICES=0
export N_GPUS=1

# Example: Fed-MAE fine-tuning only (requires prior mae_pre checkpoints locally)
bash experiments/run_paper_table2_leafnet_full.sh mae_ft

# Full Table II driver (stages: scratch, imagenet_*, mae_pre, mae_ft, …)
bash experiments/run_paper_table2_leafnet_full.sh help
```

**Stages:** `download_weights` | `mae_pre` | `mae_ft` | `scratch` | `imagenet_mae` | `imagenet_supervised` | `imagenet_beit` | `beit_pre` | `beit_ft` | `all`

If GPU memory is limited during BEiT pretrain:

```bash
export BEIT_PRE_BS=64
export FT_BS=64
```

### 4. Parse results

```bash
python3 experiments/parse_paper_logs.py experiments/paper_runs
```

---

## Reproducibility

| Included in git | Not included (size) |
|-----------------|---------------------|
| Source code (`src/ssl_fl/`) | `*.pth` checkpoints |
| Experiment scripts | Raw LeafNet images |
| `paper_runs/*/log.txt` (metrics) | `mae_pre_*` checkpoint archives (~600GB+ full suite) |
| LaTeX report | `log_file.txt` (verbose logs; optional locally) |

To reproduce finetuning from scratch, download ImageNet init weights:

```bash
bash experiments/run_paper_table2_leafnet_full.sh download_weights
```

Fed-MAE pretraining requires running `mae_pre` per split (1600 communication rounds each) — plan significant GPU time.

---

## Relation to prior work

This codebase extends the public [**SSL-FL**](https://github.com/rui-yan/SSL-FL) / Fed-MAE implementation. We add:

- LeafNet CSV interface and **paper-aligned Dirichlet splits**
- Orchestration script for **Table II–style** rows on LeafNetBinary5
- ImageNet supervised ViT export via **timm 0.3.2**
- Optional Fed-BEiT path (VAE tokenizer required)

Please cite:

```bibtex
@article{yan2023label,
  title={Label-Efficient Self-Supervised Federated Learning for Tackling Data Heterogeneity in Medical Imaging},
  author={Yan, Rui and Qu, Liangqiong and others},
  journal={arXiv preprint arXiv:2205.08576},
  year={2023}
}
```

---

## Documentation

| Document | Description |
|----------|-------------|
| [`docs/report/DeepLearningProjectReport.tex`](docs/report/DeepLearningProjectReport.tex) | Full project report |
| [`experiments/TABLE2_MANIFEST.md`](experiments/TABLE2_MANIFEST.md) | Run folder ↔ paper table mapping |
| [`experiments/RESULTS_TABLE.md`](experiments/RESULTS_TABLE.md) | Results summary |

---

## License

MIT License — see [LICENSE](LICENSE). LeafNet dataset terms apply separately to image data.

---

## Contact

- Mehak Arshid — mehak.arshid@ozu.edu.tr  
- Muhammad Raees Azam — raees.azam@ozu.edu.tr
