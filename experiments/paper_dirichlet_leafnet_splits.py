#!/usr/bin/env python3
"""
Paper (Yan et al., arXiv:2205.08576) Sec. IV-B1: Dirichlet partitions with
concentration α ∈ {100, 1.0, 0.5} → Split-1 (near-IID), Split-2, Split-3 (severe).

Implements the same procedure as FL Implementation/data/data_split.py but
writes one filename per line (compatible with Fed-MAE loaders).

Outputs (does not overwrite prepare_leafnet split_1):
  <LeafNetBinary5>/5_clients/paper_split_1/ … paper_split_3/
  each with client_1.csv … client_5.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

import numpy as np

# Reuse SSL-FL reference implementation (same random seed 2022)
_SCRIPTS = os.path.join(os.path.dirname(__file__), "..", "scripts")
sys.path.insert(0, _SCRIPTS)
from data_split import non_iid_split_dirichlet  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data_root",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "..", "data", "LeafNetBinary5"),
    )
    p.add_argument("--n_clients", type=int, default=5)
    p.add_argument(
        "--alphas",
        type=float,
        nargs=3,
        default=[100.0, 1.0, 0.5],
        help="Match paper: 100 → Split-1, 1.0 → Split-2, 0.5 → Split-3",
    )
    args = p.parse_args()

    central_train = os.path.join(args.data_root, "central", "train.csv")
    labels_path = os.path.join(args.data_root, "labels.csv")
    train_names = list({line.strip().split(",")[0] for line in open(central_train)})
    labels = {
        line.strip().split(",")[0]: float(line.strip().split(",")[1])
        for line in open(labels_path)
    }
    train_names = [n for n in train_names if n in labels]
    y = np.array([labels[n] for n in train_names], dtype=np.float64)

    for split_idx, alpha in enumerate(args.alphas, start=1):
        split_name = f"paper_split_{split_idx}"
        out_dir = os.path.join(args.data_root, "5_clients", split_name)
        os.makedirs(out_dir, exist_ok=True)
        net_map = non_iid_split_dirichlet(y, args.n_clients, n_classes=2, beta=alpha)
        print(f"\n=== {split_name} (alpha={alpha}) ===")
        for cid in range(args.n_clients):
            idxs = net_map[cid]
            names = [train_names[i] for i in idxs]
            labs = y[idxs]
            c = Counter(labs.tolist())
            print(f"  client {cid+1}: n={len(names)} label_hist {dict(c)}")
            path = os.path.join(out_dir, f"client_{cid+1}.csv")
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(names) + ("\n" if names else ""))
        print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
