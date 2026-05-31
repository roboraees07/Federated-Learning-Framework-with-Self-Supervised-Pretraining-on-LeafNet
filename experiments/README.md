# Experiments

Paper-aligned runs for **Yan et al. (arXiv:2205.08576)** Table II on **LeafNetBinary5**.

## Main entry point

```bash
# From repository root
bash experiments/run_paper_table2_leafnet_full.sh <stage>
```

## Key files

| File | Purpose |
|------|---------|
| `run_paper_table2_leafnet_full.sh` | Runs all stages (MAE, scratch, ImageNet baselines, optional BEiT) |
| `paper_dirichlet_leafnet_splits.py` | Creates `paper_split_1/2/3` under `data/LeafNetBinary5/5_clients/` |
| `parse_paper_logs.py` | Best `test_acc1` per `paper_runs/*/log.txt` |
| `compute_classwise_metrics.py` | Per-class recall / UAR (needs local checkpoints) |
| `TABLE2_MANIFEST.md` | Maps output directories to paper rows |
| `RESULTS_TABLE.md` | Published accuracy table |

## Bundled results

`paper_runs/*/log.txt` contains completed **fine-tuning** runs (five Table II rows, four splits each). Checkpoints are excluded from git; re-run stages locally to regenerate `.pth` files.
