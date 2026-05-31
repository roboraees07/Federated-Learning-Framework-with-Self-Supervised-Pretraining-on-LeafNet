#!/usr/bin/env python3
"""Compute per-class recall and UAR for paper_runs fine-tune experiments.

Usage:
  python3 compute_classwise_metrics.py \
    --paper-runs "/home/mehak/Mehak Thesis/LeafNet Comparison with Paper/paper_runs" \
    --data-root "/home/mehak/Mehak Thesis/FL Implementation/data/LeafNetBinary5"
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from sklearn.metrics import confusion_matrix, recall_score
from torch.utils.data import DataLoader


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--paper-runs", type=str, required=True)
    p.add_argument("--data-root", type=str, required=True)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output-json", type=str, default="")
    p.add_argument(
        "--include",
        type=str,
        default="",
        help="Only evaluate experiments containing this substring (e.g., 'mae_ft_').",
    )
    p.add_argument(
        "--max-experiments",
        type=int,
        default=0,
        help="Optional cap for number of experiments to evaluate (0 = no cap).",
    )
    p.add_argument(
        "--checkpoint-policy",
        type=str,
        default="best_from_log",
        choices=["latest", "best_from_log"],
        help="Checkpoint selection policy per experiment.",
    )
    return p.parse_args()


def infer_split_type(exp_name: str) -> str:
    m = re.search(r"_(central|paper_split_[123])$", exp_name)
    if not m:
        raise ValueError(f"Cannot infer split_type from experiment name: {exp_name}")
    return m.group(1)


def infer_model(exp_name: str) -> tuple[str, str, bool]:
    """Return (backend, timm/arch name, global_pool) for ViT-B fine-tune checkpoints."""
    if exp_name.startswith("imagenet_beit_ft_") or exp_name.startswith("beit_ft_"):
        return "beit", "beit_base_patch16_224", True  # unused for BEiT
    if exp_name.startswith("imagenet_supervised_ft_"):
        # Matches `run_paper_table2_leafnet_full.sh` mae_finetune_supervised_imagenet_init (--cls_token).
        return "mae", "vit_base_patch16", False
    return "mae", "vit_base_patch16", True


def latest_ckpt(exp_dir: Path) -> Path | None:
    numeric: list[tuple[int, Path]] = []
    best_ckpt: Path | None = None
    for p in exp_dir.glob("checkpoint-*.pth"):
        tag = p.stem.split("-")[-1]
        if tag.isdigit():
            numeric.append((int(tag), p))
        elif tag == "best":
            best_ckpt = p
    if numeric:
        numeric.sort(key=lambda t: t[0])
        return numeric[-1][1]
    return best_ckpt


def best_epoch_from_log(exp_dir: Path) -> int | None:
    log_path = exp_dir / "log.txt"
    if not log_path.is_file():
        return None
    best_acc = None
    best_epoch = None
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or '"test_acc1"' not in line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "test_acc1" not in obj or "epoch" not in obj:
            continue
        acc = float(obj["test_acc1"])
        epoch = int(obj["epoch"])
        if best_acc is None or acc > best_acc:
            best_acc = acc
            best_epoch = epoch
    return best_epoch


def pick_checkpoint(exp_dir: Path, policy: str) -> Path | None:
    if policy == "latest":
        return latest_ckpt(exp_dir)

    # best_from_log: federated logs use "epoch" as comm round / client step, which often
    # does NOT match checkpoint-*.pth numbering. Prefer trainer-written best checkpoint.
    if policy == "best_from_log":
        best_tag = exp_dir / "checkpoint-best.pth"
        if best_tag.is_file():
            return best_tag
        best_epoch = best_epoch_from_log(exp_dir)
        if best_epoch is not None:
            candidate = exp_dir / f"checkpoint-{best_epoch}.pth"
            if candidate.is_file():
                return candidate
        return latest_ckpt(exp_dir)

    return latest_ckpt(exp_dir)


def build_eval_args(data_root: str, split_type: str, model_name: str) -> SimpleNamespace:
    # Minimal args expected by DatasetFLFinetune/build_transform.
    return SimpleNamespace(
        data_path=data_root,
        data_set="LeafNet",
        input_size=224,
        split_type=split_type,
        n_clients=5,
        model_name=model_name,
        single_client="",
    )


def load_model(
    model_name: str,
    arch: str,
    checkpoint_path: Path,
    device: str,
    *,
    global_pool: bool = True,
) -> torch.nn.Module:
    code_root = Path(__file__).resolve().parents[1] / "FL Implementation" / "code"
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))

    if model_name == "mae":
        import fed_mae.models_vit as models_vit

        model = models_vit.__dict__[arch](
            num_classes=2,
            drop_path_rate=0.1,
            global_pool=global_pool,
        )
    else:
        # Register BEiT model definitions first, then create with timm.
        import fed_beit.modeling_finetune  # noqa: F401
        from timm.models import create_model

        model = create_model(
            arch,
            pretrained=False,
            num_classes=2,
            drop_rate=0.0,
            drop_path_rate=0.1,
            attn_drop_rate=0.0,
            drop_block_rate=None,
            use_mean_pooling=True,
            init_scale=0.001,
            use_rel_pos_bias=True,
            use_abs_pos_emb=False,
            init_values=0.1,
        )

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state = ckpt.get("model", ckpt)
    missing = model.load_state_dict(state, strict=False)
    if missing.missing_keys:
        print(f"[warn] missing keys for {checkpoint_path.parent.name}: {len(missing.missing_keys)}")
    if missing.unexpected_keys:
        print(f"[warn] unexpected keys for {checkpoint_path.parent.name}: {len(missing.unexpected_keys)}")

    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def eval_one(model: torch.nn.Module, loader: DataLoader, device: str) -> tuple[list[int], list[int]]:
    ys_true: list[int] = []
    ys_pred: list[int] = []
    for images, target in loader:
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        logits = model(images)
        pred = torch.argmax(logits, dim=1)
        ys_true.extend(target.cpu().tolist())
        ys_pred.extend(pred.cpu().tolist())
    return ys_true, ys_pred


def main() -> None:
    args = parse_args()
    paper_runs = Path(args.paper_runs)
    data_root = args.data_root

    code_root = Path(__file__).resolve().parents[1] / "FL Implementation" / "code"
    if str(code_root) not in sys.path:
        sys.path.insert(0, str(code_root))
    from util.data_utils import DatasetFLFinetune

    candidate_dirs = []
    for exp_dir in sorted(paper_runs.iterdir()):
        if not exp_dir.is_dir():
            continue
        exp = exp_dir.name
        if not exp.endswith(("central", "paper_split_1", "paper_split_2", "paper_split_3")):
            continue
        if "_ft_" not in exp:
            continue
        if args.include and args.include not in exp:
            continue
        candidate_dirs.append(exp_dir)

    if args.max_experiments > 0:
        candidate_dirs = candidate_dirs[: args.max_experiments]

    rows = []
    total = len(candidate_dirs)
    for i, exp_dir in enumerate(candidate_dirs, start=1):
        exp = exp_dir.name
        print(f"[{i}/{total}] Evaluating {exp_dir.name} ...")

        ckpt = pick_checkpoint(exp_dir, args.checkpoint_policy)
        if ckpt is None:
            print(f"[{i}/{total}] Skipped {exp_dir.name} (no checkpoint)")
            continue

        split_type = infer_split_type(exp)
        model_name, arch, global_pool = infer_model(exp)
        eval_cfg = build_eval_args(data_root, split_type, model_name)

        ds = DatasetFLFinetune(args=eval_cfg, phase="test", mode="finetune")
        dl = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(args.device.startswith("cuda")),
            drop_last=False,
        )

        model = load_model(
            model_name, arch, ckpt, args.device, global_pool=global_pool
        )
        y_true, y_pred = eval_one(model, dl, args.device)

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        recalls = recall_score(y_true, y_pred, labels=[0, 1], average=None, zero_division=0)
        uar = recall_score(y_true, y_pred, average="macro", zero_division=0)
        acc = (cm[0, 0] + cm[1, 1]) / cm.sum()

        row = {
            "experiment": exp,
            "checkpoint": ckpt.name,
            "split_type": split_type,
            "accuracy": acc,
            "recall_class0": float(recalls[0]),
            "recall_class1": float(recalls[1]),
            "uar_macro_recall": float(uar),
            "confusion_matrix": cm.tolist(),
        }
        rows.append(row)
        print(
            f"[{i}/{total}] Done {exp}: "
            f"acc={100*acc:.2f}% uar={100*uar:.2f}% ({ckpt.name})"
        )

    rows.sort(key=lambda d: d["experiment"])
    print(
        f"{'experiment':<36} {'acc%':>7} {'recall_c0%':>11} {'recall_c1%':>11} {'uar%':>7} {'checkpoint':>14}"
    )
    for r in rows:
        print(
            f"{r['experiment']:<36} "
            f"{100*r['accuracy']:7.2f} "
            f"{100*r['recall_class0']:11.2f} "
            f"{100*r['recall_class1']:11.2f} "
            f"{100*r['uar_macro_recall']:7.2f} "
            f"{r['checkpoint']:>14}"
        )

    if args.output_json:
        out = Path(args.output_json)
        out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to: {out}")


if __name__ == "__main__":
    main()
