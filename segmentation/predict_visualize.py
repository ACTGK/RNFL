

import argparse
import os
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from model_ae import DualDecoderAutoencoder  # noqa: E402
from train import RNFLDataset, list_paired_paths, split_paths  # noqa: E402


DEFAULT_CHECKPOINT = "best_model_full.pth"
DEFAULT_OUT_DIR = "predictions"



def load_model(checkpoint_path, device):
    
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    state = torch.load(str(ckpt_path), map_location=device)
    
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    model = DualDecoderAutoencoder(
        in_ch=1, base_ch=32, latent_ch=256, mask_use_skips=True
    ).to(device)

    missing, unexpected = model.load_state_dict(state, strict=False)
    loaded = len(model.state_dict()) - len(missing)
    if loaded == 0:
        raise RuntimeError(
            f"No matching parameters loaded from {ckpt_path}; "
            "checkpoint architecture does not match DualDecoderAutoencoder."
        )
    if missing:
        
        print(f"[load] {len(missing)} parameter(s) not present in checkpoint "
              f"(expected for mask-only exports, e.g. {missing[0]}).")
    if unexpected:
        print(f"[load] Ignoring {len(unexpected)} unexpected parameter(s), "
              f"e.g. {unexpected[0]}.")

    
    
    has_recon = not any(name.startswith("recon_decoder.") for name in missing)
    if not has_recon:
        print("[load] Reconstruction decoder weights are absent -- the "
              "regenerated green-CLAHE panel will be skipped.")

    model.eval()
    return model, has_recon



def compute_metrics(pred_binary, gt_mask, eps=1e-6):
    
    inter = float((pred_binary * gt_mask).sum())
    dice = (2 * inter + eps) / (float(pred_binary.sum() + gt_mask.sum()) + eps)
    union = float(((pred_binary + gt_mask) > 0).sum())
    iou = (inter + eps) / (union + eps)
    return dice, iou



def predict_sample(model, image_tensor, device, threshold=0.5, with_recon=False):
    
    with torch.no_grad():
        batch = image_tensor.unsqueeze(0).to(device)
        if with_recon:
            recon, prob = model.predict_all(batch)
            recon_np = recon.squeeze().cpu().numpy()
        else:
            prob = model.predict_mask(batch)  
            recon_np = None
        prob_np = prob.squeeze().cpu().numpy()
    return prob_np, (prob_np > threshold).astype(np.float32), recon_np



def compute_recon_metrics(recon_np, image_np):
    
    diff = recon_np.astype(np.float64) - image_np.astype(np.float64)
    mae = float(np.abs(diff).mean())
    mse = float((diff ** 2).mean())
    psnr = float("inf") if mse == 0 else float(10.0 * np.log10(1.0 / mse))
    return mae, psnr



def save_panel(image_np, gt_np, pred_np, out_path, recon_np=None, title=None,
               dice=None, iou=None, mae=None, psnr=None):
    
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_panels = 4 if recon_np is not None else 3
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5.4))

    idx = 0
    axes[idx].imshow(image_np, cmap="gray", vmin=0, vmax=1)
    axes[idx].set_title("Green-channel CLAHE input")
    idx += 1

    if recon_np is not None:
        recon_title = "Regenerated green-CLAHE"
        if mae is not None and psnr is not None:
            psnr_txt = "inf" if np.isinf(psnr) else f"{psnr:.2f}"
            recon_title += f" (MAE {mae:.4f} | PSNR {psnr_txt} dB)"
        axes[idx].imshow(recon_np, cmap="gray", vmin=0, vmax=1)
        axes[idx].set_title(recon_title)
        idx += 1

    axes[idx].imshow(gt_np, cmap="gray", vmin=0, vmax=1)
    axes[idx].set_title("Ground-truth mask")
    idx += 1

    pred_title = "Predicted mask"
    if dice is not None and iou is not None:
        pred_title += f" (Dice {dice:.4f} | IoU {iou:.4f})"
    axes[idx].imshow(pred_np, cmap="gray", vmin=0, vmax=1)
    axes[idx].set_title(pred_title)

    for ax in axes:
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=13)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path



def save_triptych(image_np, gt_np, pred_np, out_path, title=None, dice=None, iou=None):
    
    return save_panel(image_np, gt_np, pred_np, out_path,
                      recon_np=None, title=title, dice=dice, iou=iou)


def _sample_id(image_path, prefix=None):
    
    prefix = prefix if prefix is not None else os.getenv("RNFL_INPUT_PREFIX", "gc")
    stem = Path(image_path).stem
    if prefix and stem.lower().startswith(prefix.lower()):
        return stem[len(prefix):]
    return stem


def _select_pairs(args):
    
    if args.image and args.mask:
        return [(args.image, args.mask)]

    image_paths, mask_paths = list_paired_paths(dataset_dir=args.dataset_dir)

    if args.split != "all":
        
        splits = split_paths(image_paths, mask_paths)
        image_paths, mask_paths = splits[args.split]

    pairs = list(zip(image_paths, mask_paths))

    if args.sample_id:
        wanted = args.sample_id.lower()
        pairs = [p for p in pairs if _sample_id(p[0]).lower() == wanted]
        if not pairs:
            raise SystemExit(
                f"Sample id '{args.sample_id}' not found in split '{args.split}'."
            )
        return pairs

    return pairs[: max(1, args.num_samples)]


def _build_parser():
    parser = argparse.ArgumentParser(
        description="Visualize AE RNFL predictions as a "
                    "(CLAHE input | regenerated CLAHE | ground truth | prediction) figure."
    )
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT,
                        help=f"Path to the trained checkpoint (default: {DEFAULT_CHECKPOINT}).")
    parser.add_argument("--dataset-dir", default=None,
                        help="Dataset root. Defaults to RNFL_DATASET_DIR or the train.py default.")
    parser.add_argument("--split", choices=["val", "train", "test", "all"], default="val",
                        help="Which split to sample from (default: val).")
    parser.add_argument("--num-samples", type=int, default=3,
                        help="Number of samples to visualize (default: 3).")
    parser.add_argument("--sample-id", default=None,
                        help="Visualize one specific sample id, e.g. TRAIN000122.")
    parser.add_argument("--image", default=None,
                        help="Explicit input image path (use together with --mask).")
    parser.add_argument("--mask", default=None,
                        help="Explicit ground-truth mask path (use together with --image).")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                        help=f"Directory for the saved figures (default: {DEFAULT_OUT_DIR}).")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Probability threshold for binarizing the mask (default: 0.5).")
    parser.add_argument("--no-recon", action="store_true",
                        help="Skip the reconstruction decoder / regenerated green-CLAHE panel.")
    parser.add_argument("--save-recon", action="store_true",
                        help="Also save each regenerated green-CLAHE image as a standalone PNG.")
    parser.add_argument("--device", default=None,
                        help="Torch device override, e.g. 'cpu' or 'cuda'.")
    return parser



def main():
    
    args = _build_parser().parse_args()

    if bool(args.image) != bool(args.mask):
        raise SystemExit("--image and --mask must be provided together.")

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"[setup] device={device}")

    model, has_recon = load_model(args.checkpoint, device)
    use_recon = has_recon and not args.no_recon
    print(f"[setup] loaded checkpoint: {args.checkpoint} "
          f"(reconstruction panel: {'on' if use_recon else 'off'})")

    pairs = _select_pairs(args)
    print(f"[data] visualizing {len(pairs)} sample(s)")

    out_dir = Path(args.out_dir)
    dices, ious, maes, psnrs = [], [], [], []

    for img_path, msk_path in pairs:
        
        
        ds = RNFLDataset([img_path], [msk_path])
        image_tensor, gt_tensor = ds[0]

        prob_np, pred_np, recon_np = predict_sample(
            model, image_tensor, device,
            threshold=args.threshold, with_recon=use_recon,
        )
        image_np = image_tensor.squeeze().numpy()
        gt_np = gt_tensor.squeeze().numpy()

        dice, iou = compute_metrics(pred_np, gt_np)
        dices.append(dice)
        ious.append(iou)

        mae = psnr = None
        if recon_np is not None:
            mae, psnr = compute_recon_metrics(recon_np, image_np)
            maes.append(mae)
            if not np.isinf(psnr):
                psnrs.append(psnr)

        sid = _sample_id(img_path)
        out_path = save_panel(
            image_np, gt_np, pred_np,
            out_dir / f"pred_{sid}.png",
            recon_np=recon_np,
            title=f"Sample {sid}",
            dice=dice, iou=iou, mae=mae, psnr=psnr,
        )

        
        
        if recon_np is not None and args.save_recon:
            recon_path = out_dir / f"recon_{sid}.png"
            recon_path.parent.mkdir(parents=True, exist_ok=True)
            plt.imsave(str(recon_path), recon_np, cmap="gray", vmin=0, vmax=1)
            print(f"[saved] {recon_path}")

        msg = (f"[saved] {out_path} (Dice={dice:.4f}, IoU={iou:.4f}, "
               f"pred_prob_max={prob_np.max():.3f}")
        if mae is not None:
            psnr_txt = "inf" if np.isinf(psnr) else f"{psnr:.2f}"
            msg += f", recon_MAE={mae:.4f}, recon_PSNR={psnr_txt}dB"
        print(msg + ")")

    if dices:
        summary = (f"[summary] mean Dice={np.mean(dices):.4f} | "
                   f"mean IoU={np.mean(ious):.4f} over {len(dices)} sample(s)")
        if maes:
            summary += f" | mean recon MAE={np.mean(maes):.4f}"
        if psnrs:
            summary += f" | mean recon PSNR={np.mean(psnrs):.2f}dB"
        print(summary)


if __name__ == "__main__":
    main()
