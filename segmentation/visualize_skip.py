

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")  
import matplotlib.pyplot as plt  # noqa: E402


sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_ae_gnn2 import get_checkpoint_paths  # noqa: E402
from train import DEFAULT_INPUT_PREFIX, RNFLDataset, list_paired_paths  # noqa: E402
from train_ae_gnn2 import (  # noqa: E402
    DEFAULT_SPLIT_JSON,
    _sample_id_from_path,
    build_model,
    split_paths_from_json,
)



def load_skip_model(checkpoint_path, device):
    
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    
    os.environ.pop("RNFL_AE_GNN2_INIT_CKPT", None)
    model = build_model(device)

    state = torch.load(checkpoint_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not any(k.startswith("recon_decoder.") for k in state):
        raise RuntimeError(
            f"{checkpoint_path} looks like a mask-only export; the predicted green "
            "CLAHE panel needs the full checkpoint (recon decoder included)."
        )
    model.load_state_dict(state, strict=True)
    model.eval()
    return model



def mask_metrics(pred_binary, gt_mask, eps=1e-6):
    
    pred = pred_binary.astype(bool)
    gt = gt_mask.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    pred_sum, gt_sum = pred.sum(), gt.sum()
    union = np.logical_or(pred, gt).sum()
    dice = (2.0 * inter + eps) / (pred_sum + gt_sum + eps)
    iou = (inter + eps) / (union + eps)
    return float(dice), float(iou)



def recon_metrics(recon, image):
    
    diff = recon.astype(np.float64) - image.astype(np.float64)
    mae = float(np.abs(diff).mean())
    mse = float((diff ** 2).mean())
    psnr = float("inf") if mse == 0 else float(10.0 * math.log10(1.0 / mse))
    return mae, psnr



def save_quad_panel(image_np, recon_np, gt_np, pred_np, out_path, title=None,
                    dice=None, iou=None, mae=None, psnr=None):
    
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.4))

    recon_title = "Predicted green CLAHE"
    if mae is not None and psnr is not None:
        psnr_txt = "inf" if math.isinf(psnr) else f"{psnr:.2f}"
        recon_title += f"\nMAE {mae:.4f} | PSNR {psnr_txt} dB"

    pred_title = "Predicted mask"
    if dice is not None and iou is not None:
        pred_title += f"\nDice {dice:.4f} | IoU {iou:.4f}"

    panels = (
        (image_np, "Green CLAHE input"),
        (recon_np, recon_title),
        (gt_np, "Original mask"),
        (pred_np, pred_title),
    )
    for ax, (arr, ttl) in zip(axes, panels):
        ax.imshow(arr, cmap="gray", vmin=0, vmax=1)
        ax.set_title(ttl)
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _select_test_pairs(split_json, subset):
    
    image_paths, mask_paths = list_paired_paths()
    split_json = Path(split_json)
    if not split_json.is_file():
        raise FileNotFoundError(
            f"Split file not found: {split_json}. The fixed split is required so the "
            "rendered cases match the trainer's held-out set."
        )
    splits = split_paths_from_json(image_paths, mask_paths, split_json, strict=False)
    if subset not in splits:
        raise ValueError(f"Unknown subset '{subset}', expected one of {tuple(splits)}")
    return splits[subset]


def _build_parser():
    
    default_paths = get_checkpoint_paths(create=False)
    p = argparse.ArgumentParser(
        description="Render 1x4 panels (green CLAHE, predicted green CLAHE, original "
                    "mask, predicted mask) for the fixed test split using the Option B "
                    "skip-GNN autoencoder.",
    )
    p.add_argument("--checkpoint",
                   default=os.getenv("RNFL_AE_GNN2_VIS_CKPT") or str(default_paths["full"]),
                   help="Full Option B checkpoint (default: best-by-Dice checkpoint).")
    p.add_argument("--output-dir",
                   default=os.getenv("RNFL_AE_GNN2_VIS_DIR")
                   or str(default_paths["dir"] / "visualizations_test"),
                   help="Where to write the PNG panels and metrics files.")
    p.add_argument("--split-json",
                   default=os.getenv("RNFL_SPLIT_JSON") or str(DEFAULT_SPLIT_JSON),
                   help="Fixed split file (default: ae/split.json).")
    p.add_argument("--subset", default="test", choices=("train", "val", "test"),
                   help="Split subset to visualize (default: test).")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Probability threshold for the binary predicted mask.")
    p.add_argument("--limit", type=int, default=None,
                   help="Render only the first N cases.")
    p.add_argument("--device", default=None, help="cpu or cuda (default: auto).")
    return p



def main(argv=None):
    
    args = _build_parser().parse_args(argv)

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"[device] {device}")

    model = load_skip_model(args.checkpoint, device)
    print(f"[model] loaded {args.checkpoint}")

    test_imgs, test_masks = _select_test_pairs(args.split_json, args.subset)
    if args.limit is not None:
        test_imgs, test_masks = test_imgs[:args.limit], test_masks[:args.limit]
    if not test_imgs:
        raise RuntimeError(f"No '{args.subset}' cases found via {args.split_json}")
    print(f"[dataset] {len(test_imgs)} '{args.subset}' cases from {args.split_json}")

    dataset = RNFLDataset(green_clahe_paths=test_imgs, mask_paths=test_masks)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    input_prefix = os.getenv("RNFL_INPUT_PREFIX", DEFAULT_INPUT_PREFIX)
    records = []

    with torch.no_grad():
        for idx in range(len(dataset)):
            img_t, mask_t = dataset[idx]
            sid = _sample_id_from_path(test_imgs[idx], input_prefix)

            recon_t, prob_t = model.predict_all(img_t.unsqueeze(0).to(device))

            image_np = img_t[0].numpy()
            gt_np = mask_t[0].numpy()
            recon_np = recon_t[0, 0].clamp(0, 1).cpu().numpy()
            prob_np = prob_t[0, 0].cpu().numpy()
            pred_np = (prob_np > args.threshold).astype(np.float32)

            dice, iou = mask_metrics(pred_np, gt_np)
            mae, psnr = recon_metrics(recon_np, image_np)

            out_path = out_dir / f"{sid}_quad.png"
            save_quad_panel(image_np, recon_np, gt_np, pred_np, out_path,
                            title=f"Sample {sid} (Option B skip-GNN)",
                            dice=dice, iou=iou, mae=mae, psnr=psnr)

            records.append({
                "sample_id": sid,
                "image": str(test_imgs[idx]),
                "mask": str(test_masks[idx]),
                "figure": str(out_path),
                "dice": dice,
                "iou": iou,
                "mae": mae,
                "psnr": None if math.isinf(psnr) else psnr,
            })
            print(f"[{idx + 1:3d}/{len(dataset)}] {sid}: dice={dice:.4f} iou={iou:.4f} "
                  f"mae={mae:.4f} -> {out_path.name}")

    
    mean_dice = float(np.mean([r["dice"] for r in records]))
    mean_iou = float(np.mean([r["iou"] for r in records]))
    mean_mae = float(np.mean([r["mae"] for r in records]))
    finite_psnr = [r["psnr"] for r in records if r["psnr"] is not None]
    mean_psnr = float(np.mean(finite_psnr)) if finite_psnr else None

    summary = {
        "variant": "ae_gnn_skip",
        "checkpoint": str(args.checkpoint),
        "split_json": str(args.split_json),
        "subset": args.subset,
        "threshold": args.threshold,
        "num_cases": len(records),
        "mean_dice": mean_dice,
        "mean_iou": mean_iou,
        "mean_mae": mean_mae,
        "mean_psnr": mean_psnr,
        "cases": records,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["sample_id", "dice", "iou", "mae", "psnr", "figure"]
        )
        writer.writeheader()
        for r in records:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    print(f"\n[summary] {len(records)} cases | mean Dice {mean_dice:.4f} | "
          f"mean IoU {mean_iou:.4f} | mean MAE {mean_mae:.4f}"
          + (f" | mean PSNR {mean_psnr:.2f} dB" if mean_psnr is not None else ""))
    print(f"[output] figures + metrics written to {out_dir}")


if __name__ == "__main__":
    main()
