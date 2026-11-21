import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg


sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_ae_gnn2 import get_checkpoint_paths
from train import DEFAULT_INPUT_PREFIX, RNFLDataset, list_paired_paths
from train_ae_gnn2 import (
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


    if any(key.startswith("recon_decoder.") for key in state):
        model.load_state_dict(state, strict=True)
    else:
        model.export_mask_only().load_state_dict(state, strict=True)

    model.eval()
    return model


def save_mask_image(mask_np, out_path):
    arr = np.clip(np.asarray(mask_np, dtype=np.float32), 0.0, 1.0)
    mpimg.imsave(str(out_path), arr, cmap="gray", vmin=0.0, vmax=1.0, format="png")


def copy_original_image(src_path, out_dir, sample_id):
    src = Path(src_path)
    if not src.is_file():
        raise FileNotFoundError(f"Original image not found: {src}")
    dst = Path(out_dir) / f"{sample_id}_original{src.suffix or '.png'}"
    shutil.copy2(src, dst)
    return dst


def predict_mask(model, image_tensor, device, threshold=0.5, as_probability=False):
    with torch.no_grad():
        prob_t = model.predict_mask(image_tensor.unsqueeze(0).to(device))
    prob_np = prob_t[0, 0].cpu().numpy()
    if as_probability:
        return prob_np.astype(np.float32)
    return (prob_np > threshold).astype(np.float32)


def _select_pairs(split_json, subset):
    image_paths, mask_paths = list_paired_paths()
    split_json = Path(split_json)
    if not split_json.is_file():
        raise FileNotFoundError(
            f"Split file not found: {split_json}. The fixed split is required so the "
            "exported cases match the trainer's held-out set."
        )
    splits = split_paths_from_json(image_paths, mask_paths, split_json, strict=False)
    if subset not in splits:
        raise ValueError(f"Unknown subset '{subset}', expected one of {tuple(splits)}")
    return splits[subset]


def _build_parser():
    default_paths = get_checkpoint_paths(create=False)
    p = argparse.ArgumentParser(
        description="Export only the raw predicted masks (one PNG per sample id, no "
                    "titles or annotations) using the Option B skip-GNN autoencoder.",
    )
    p.add_argument("--checkpoint",
                   default=os.getenv("RNFL_AE_GNN2_VIS_CKPT") or str(default_paths["full"]),
                   help="Option B checkpoint (default: best-by-Dice checkpoint).")
    p.add_argument("--output-dir",
                   default=os.getenv("RNFL_AE_GNN2_MASK_DIR")
                   or str(default_paths["dir"] / "predicted_masks"),
                   help="Where to write the predicted mask PNGs.")
    p.add_argument("--split-json",
                   default=os.getenv("RNFL_SPLIT_JSON") or str(DEFAULT_SPLIT_JSON),
                   help="Fixed split file (default: segmentation/split.json).")
    p.add_argument("--subset", default="test", choices=("train", "val", "test"),
                   help="Split subset to export (default: test).")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Probability threshold for the binary predicted mask.")
    p.add_argument("--probability", action="store_true",
                   help="Save the raw probability map instead of the binary mask.")
    p.add_argument("--limit", type=int, default=None,
                   help="Export only the first N cases.")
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

    imgs, masks = _select_pairs(args.split_json, args.subset)
    if args.limit is not None:
        imgs, masks = imgs[:args.limit], masks[:args.limit]
    if not imgs:
        raise RuntimeError(f"No '{args.subset}' cases found via {args.split_json}")
    print(f"[dataset] {len(imgs)} '{args.subset}' cases from {args.split_json}")

    dataset = RNFLDataset(green_clahe_paths=imgs, mask_paths=masks)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    input_prefix = os.getenv("RNFL_INPUT_PREFIX", DEFAULT_INPUT_PREFIX)

    for idx in range(len(dataset)):
        img_t, _ = dataset[idx]
        sid = _sample_id_from_path(imgs[idx], input_prefix)

        pred_np = predict_mask(
            model, img_t, device,
            threshold=args.threshold,
            as_probability=args.probability,
        )


        out_path = out_dir / f"{sid}.png"
        save_mask_image(pred_np, out_path)


        orig_path = copy_original_image(imgs[idx], out_dir, sid)
        print(f"[{idx + 1:3d}/{len(dataset)}] {sid} -> "
              f"{out_path.name} + {orig_path.name}")

    print(f"[output] {len(dataset)} predicted masks and original images "
          f"written to {out_dir}")


if __name__ == "__main__":
    main()
