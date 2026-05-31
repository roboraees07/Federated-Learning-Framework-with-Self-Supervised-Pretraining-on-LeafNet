#!/usr/bin/env python3
"""Save ImageNet-supervised ViT-B/16 weights in MAE finetune format: {'model': state_dict}.

Uses the same `fed_mae.models_vit.vit_base_patch16` as fine-tuning with `--cls_token`
(global_pool=False) so keys match the JAX-style ViT-B checkpoint timm provides.

Usage:
  export TORCH_HOME="/path/to/cache"   # optional; defaults to ./.torch_hub next to this file
  python export_timm_supervised_vit_checkpoint.py -o paper_checkpoints/vit_imagenet_supervised_base.pth
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "-o",
        "--output",
        type=str,
        default="",
        help="Output .pth path (default: <this_dir>/paper_checkpoints/vit_imagenet_supervised_base.pth)",
    )
    args = p.parse_args()

    here = Path(__file__).resolve().parent
    default_torch_home = here / ".torch_hub"
    os.environ.setdefault("TORCH_HOME", str(default_torch_home))
    default_torch_home.mkdir(parents=True, exist_ok=True)

    code_root = here.parent / "FL Implementation" / "code"
    sys.path.insert(0, str(code_root))

    import timm  # noqa: E402
    import fed_mae.models_vit as models_vit  # noqa: E402

    assert timm.__version__ == "0.3.2", f"Expected timm==0.3.2, got {timm.__version__}"

    out = Path(args.output) if args.output else here / "paper_checkpoints" / "vit_imagenet_supervised_base.pth"
    out.parent.mkdir(parents=True, exist_ok=True)

    model = models_vit.vit_base_patch16(num_classes=1000, drop_path_rate=0.0, global_pool=False)
    pt = timm.create_model("vit_base_patch16_224", pretrained=True)
    msg = model.load_state_dict(pt.state_dict(), strict=True)
    assert not msg.missing_keys and not msg.unexpected_keys

    torch.save({"model": model.state_dict()}, str(out))
    print(f"Wrote {out} ({out.stat().st_size // 1048576} MiB approx)")


if __name__ == "__main__":
    main()
