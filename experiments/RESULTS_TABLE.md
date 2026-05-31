# Results — LeafNetBinary5 (Table II layout)

**Metric:** global test accuracy (`test_acc1` on pooled `test.csv`) after federated fine-tuning.

**Splits:** `central` = pooled train; `paper_split_{1,2,3}` = Dirichlet α ∈ {100, 1.0, 0.5}.

**Refresh:** `python3 parse_paper_logs.py paper_runs`

---

## Fine-tune accuracy (%)

| Pre-training | Setup | Central | Split-1 | Split-2 | Split-3 |
|----------------|--------|---------|---------|---------|---------|
| None (scratch), 1000 FL rounds | Federated | 95.84 | 91.73 | 88.25 | 88.77 |
| ImageNet supervised ViT-B/16 | Centralized init | 99.53 | 99.55 | 99.46 | 99.47 |
| ImageNet MAE init | Centralized | 99.03 | 97.98 | 94.19 | 95.34 |
| ImageNet BEiT init | Centralized | 97.37 | 89.91 | 78.78 | 80.64 |
| Fed-MAE | Distributed SSL + FT | 99.07 | 98.57 | 98.23 | 98.30 |

**Scope:** Fed-BEiT experiments are implemented in code but not included in this submission table (future work).

Sources: `paper_runs/*/log.txt` (best `test_acc1` via `parse_paper_logs.py`).

---

## Per-class metrics

Requires local checkpoints and dataset. Run:

```bash
bash experiments/run_classwise_all_ft.sh
```

Output: `experiments/results/classwise_metrics_all_ft.json`.
