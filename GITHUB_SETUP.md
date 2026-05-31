# Publishing this repository on GitHub

## 1. Create the repository on GitHub

1. Log in to [github.com](https://github.com).
2. **New repository** → name e.g. `Federated-Learning-Framework-with-Self-Supervised-Pretraining-on-LeafNet`.
3. **Do not** initialize with README (this folder already has one).
4. Copy the remote URL, e.g. `git@github.com:roboraees07/Federated-Learning-Framework-with-Self-Supervised-Pretraining-on-LeafNet.git`.

## 2. Initialize git locally

```bash
cd "/home/mehak/Mehak Thesis/Federated-Learning-Framework-with-Self-Supervised-Pretraining-on-LeafNet"

git init
git add .
git status   # confirm no huge .pth / images are staged
git commit -m "Initial release: Fed-MAE on LeafNet with experiment logs and report"
```

## 3. Push

```bash
git branch -M main
git remote add origin git@github.com:roboraees07/Federated-Learning-Framework-with-Self-Supervised-Pretraining-on-LeafNet.git
git push -u origin main
```

## 4. After push (recommended)

- Edit `README.md` and `CITATION.cff`: replace `roboraees07` with your GitHub handle.
- **About** → add description: *Federated MAE / ViT experiments on LeafNet for label-efficient leaf disease classification.*
- Add topics: `federated-learning`, `self-supervised-learning`, `vision-transformer`, `plant-disease`, `leafnet`, `mae`.
- Enable **Issues** if you want questions from reviewers.

## 5. Optional: Git LFS

Only needed if you later add small checkpoints or figures. Default repo excludes all `*.pth`.

## 6. What reviewers see without GPUs

- Full **source code** and **experiment scripts**
- **Training logs** (`experiments/paper_runs/*/log.txt`)
- **Results table** and **LaTeX report**
- Instructions to obtain LeafNet data and re-run
