# Project report (LaTeX)

Source: `DeepLearningProjectReport.tex` (Ozyegin University deep learning project).

## Build

```bash
cd docs/report
pdflatex DeepLearningProjectReport.tex
bibtex DeepLearningProjectReport
pdflatex DeepLearningProjectReport.tex
pdflatex DeepLearningProjectReport.tex
```

Figures:

| File | Description |
|------|-------------|
| `federated_learning_overview.png` | Federated MAE + finetune pipeline (also in `figures/`) |
| `../images/*.png` | Matplotlib exports of PGFPlots figures for the GitHub README |

Regenerate README plots: `python3 scripts/export_report_figures.py` from the repo root.

## Authors

Mehak Arshid and Muhammad Raees Azam — Department of Computer Science, Ozyegin University.
