

import os
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from model_ae import DualDecoderAutoencoder





















REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = REPO_ROOT / "data/dataset_cropped"
DEFAULT_INPUT_SUBDIR = "gcinput"
DEFAULT_MASK_SUBDIR = "mask"
DEFAULT_INPUT_PREFIX = "gc"
DEFAULT_MASK_PREFIX = "mask"
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


DEFAULT_TRAIN_FRACTION = 0.6
DEFAULT_VAL_FRACTION = 0.3
DEFAULT_TEST_FRACTION = 0.1


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = pred.reshape(pred.size(0), -1)
        target = target.reshape(target.size(0), -1)
        intersection = (pred * target).sum(dim=1)
        dice = (2 * intersection + self.smooth) / (
            pred.sum(dim=1) + target.sum(dim=1) + self.smooth
        )
        return 1 - dice.mean()


class CombinedMaskLoss(nn.Module):
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce = nn.BCELoss()
        self.dice = DiceLoss()
        self.bw = bce_weight
        self.dw = dice_weight

    def forward(self, pred, target):
        return self.bw * self.bce(pred, target) + self.dw * self.dice(pred, target)



def list_paired_paths(dataset_dir=None, input_subdir=None, mask_subdir=None,
                      input_prefix=None, mask_prefix=None):
    
    root = Path(dataset_dir or os.getenv("RNFL_DATASET_DIR") or DEFAULT_DATASET_DIR)
    img_dir = root / (input_subdir or os.getenv("RNFL_INPUT_SUBDIR") or DEFAULT_INPUT_SUBDIR)
    msk_dir = root / (mask_subdir or os.getenv("RNFL_MASK_SUBDIR") or DEFAULT_MASK_SUBDIR)

    img_prefix = (input_prefix if input_prefix is not None
                  else os.getenv("RNFL_INPUT_PREFIX", DEFAULT_INPUT_PREFIX))
    msk_prefix = (mask_prefix if mask_prefix is not None
                  else os.getenv("RNFL_MASK_PREFIX", DEFAULT_MASK_PREFIX))

    for d in (img_dir, msk_dir):
        if not d.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {d}")

    def sample_id(stem, prefix):
        
        if prefix and stem.lower().startswith(prefix.lower()):
            return stem[len(prefix):]
        return stem

    def index_by_id(directory, prefix):
        index = {}
        for p in sorted(directory.iterdir()):
            if not (p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
                continue
            index[sample_id(p.stem, prefix)] = p
        return index

    images = index_by_id(img_dir, img_prefix)
    masks = index_by_id(msk_dir, msk_prefix)

    common = sorted(set(images) & set(masks))
    if not common:
        raise FileNotFoundError(
            f"No image/mask pairs found between {img_dir} and {msk_dir}"
        )

    unmatched = (set(images) | set(masks)) - set(common)
    if unmatched:
        print(f"[dataset] Skipping {len(unmatched)} unmatched file(s): "
              f"{sorted(unmatched)[:5]}{' ...' if len(unmatched) > 5 else ''}")

    return [str(images[s]) for s in common], [str(masks[s]) for s in common]



def split_paths(image_paths, mask_paths, train_fraction=None, val_fraction=None,
                test_fraction=None, seed=None):
    
    if len(image_paths) != len(mask_paths):
        raise ValueError("image_paths and mask_paths must have the same length")

    if train_fraction is None:
        train_fraction = float(os.getenv("RNFL_TRAIN_FRACTION", str(DEFAULT_TRAIN_FRACTION)))
    if val_fraction is None:
        val_fraction = float(os.getenv("RNFL_VAL_FRACTION", str(DEFAULT_VAL_FRACTION)))
    if test_fraction is None:
        test_fraction = float(os.getenv("RNFL_TEST_FRACTION", str(DEFAULT_TEST_FRACTION)))
    if seed is None:
        seed = int(os.getenv("RNFL_SPLIT_SEED", "42"))

    total_fraction = train_fraction + val_fraction + test_fraction
    if min(train_fraction, val_fraction, test_fraction) < 0 or total_fraction <= 0:
        raise ValueError("Split fractions must be non-negative and sum to a positive value")

    n = len(image_paths)
    indices = list(range(n))
    random.Random(seed).shuffle(indices)

    
    
    n_train = int(round(n * train_fraction / total_fraction))
    n_val = int(round(n * val_fraction / total_fraction))
    n_train = min(n_train, n)
    n_val = min(n_val, n - n_train)
    n_test = n - n_train - n_val

    
    if n_train == 0 and n > 0:
        n_train, n_val, n_test = 1, max(0, n_val - 1), n - 1 - max(0, n_val - 1)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:n_train + n_val + n_test]

    def take(idx):
        return [image_paths[i] for i in idx], [mask_paths[i] for i in idx]

    return {"train": take(train_idx), "val": take(val_idx), "test": take(test_idx)}


class RNFLDataset(Dataset):
    
    def __init__(self, green_clahe_paths, mask_paths, transform=None):
        assert len(green_clahe_paths) == len(mask_paths)
        self.green_clahe_paths = green_clahe_paths
        self.mask_paths = mask_paths
        self.transform = transform

    def __len__(self):
        return len(self.green_clahe_paths)

    def __getitem__(self, idx):
        import numpy as np
        from PIL import Image

        img = Image.open(self.green_clahe_paths[idx]).convert("L").resize((512, 512))
        mask = Image.open(self.mask_paths[idx]).convert("L").resize((512, 512))

        img = torch.from_numpy(np.array(img, dtype="float32") / 255.0).unsqueeze(0)
        mask = torch.from_numpy(np.array(mask, dtype="float32") / 255.0).unsqueeze(0)
        mask = (mask > 0.5).float()  

        if self.transform:
            img, mask = self.transform(img, mask)

        return img, mask


def get_recon_weight(epoch, total_epochs, start=0.5, end=0.1):
    
    t = min(epoch / max(1, total_epochs - 1), 1.0)
    return start + (end - start) * t


def train_one_epoch(model, loader, optimizer, device, epoch, total_epochs,
                     recon_loss_fn, mask_loss_fn, w_mask=1.0):
    model.train()
    running = {"total": 0.0, "recon": 0.0, "mask": 0.0}
    w_recon = get_recon_weight(epoch, total_epochs)

    for green_clahe, gt_mask in loader:
        green_clahe = green_clahe.to(device)
        gt_mask = gt_mask.to(device)

        optimizer.zero_grad()
        recon, mask, _ = model(green_clahe)

        loss_recon = recon_loss_fn(recon, green_clahe)
        loss_mask = mask_loss_fn(mask, gt_mask)
        loss = w_recon * loss_recon + w_mask * loss_mask

        loss.backward()
        optimizer.step()

        running["total"] += loss.item()
        running["recon"] += loss_recon.item()
        running["mask"] += loss_mask.item()

    n = max(1, len(loader))
    return {k: v / n for k, v in running.items()}, w_recon


@torch.no_grad()
def dice_score(pred, target, eps=1e-6):
    pred = (pred > 0.5).float()
    inter = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return ((2 * inter + eps) / (union + eps)).mean().item()


@torch.no_grad()
def iou_score(pred, target, eps=1e-6):
    pred = (pred > 0.5).float()
    inter = (pred * target).sum(dim=(1, 2, 3))
    union = ((pred + target) > 0).float().sum(dim=(1, 2, 3))
    return ((inter + eps) / (union + eps)).mean().item()


@torch.no_grad()
def validate(model, loader, device, mask_loss_fn):
    
    model.eval()
    total_loss, total_dice, total_iou, n = 0.0, 0.0, 0.0, 0
    for green_clahe, gt_mask in loader:
        green_clahe = green_clahe.to(device)
        gt_mask = gt_mask.to(device)
        mask = model.predict_mask(green_clahe)
        total_loss += mask_loss_fn(mask, gt_mask).item()
        total_dice += dice_score(mask, gt_mask)
        total_iou += iou_score(mask, gt_mask)
        n += 1
    if n == 0:
        return 0.0, 0.0, 0.0
    return total_loss / n, total_dice / n, total_iou / n


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DualDecoderAutoencoder(in_ch=1, base_ch=32, latent_ch=256, mask_use_skips=True).to(device)

    
    
    
    image_paths, mask_paths = list_paired_paths()
    splits = split_paths(image_paths, mask_paths)
    (train_imgs, train_masks) = splits["train"]
    (val_imgs, val_masks) = splits["val"]
    (test_imgs, test_masks) = splits["test"]

    print(f"[dataset] {len(image_paths)} pairs found "
          f"(train={len(train_imgs)}, val={len(val_imgs)}, test={len(test_imgs)})")

    train_ds = RNFLDataset(green_clahe_paths=train_imgs, mask_paths=train_masks)
    val_ds = RNFLDataset(green_clahe_paths=val_imgs, mask_paths=val_masks)
    test_ds = RNFLDataset(green_clahe_paths=test_imgs, mask_paths=test_masks)

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

    recon_loss_fn = nn.L1Loss()
    mask_loss_fn = CombinedMaskLoss(bce_weight=0.5, dice_weight=0.5)

    total_epochs = 100
    best_dice = 0.0

    for epoch in range(total_epochs):
        train_metrics, w_recon = train_one_epoch(
            model, train_loader, optimizer, device, epoch, total_epochs,
            recon_loss_fn, mask_loss_fn,
        )
        val_loss, val_dice, val_iou = validate(model, val_loader, device, mask_loss_fn)
        scheduler.step()

        print(f"Epoch {epoch+1}/{total_epochs} | "
              f"w_recon={w_recon:.3f} | "
              f"train_total={train_metrics['total']:.4f} "
              f"(recon={train_metrics['recon']:.4f}, mask={train_metrics['mask']:.4f}) | "
              f"val_loss={val_loss:.4f} val_dice={val_dice:.4f} val_iou={val_iou:.4f}")

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), "best_model_full.pth")
            
            mask_only = model.export_mask_only()
            torch.save(mask_only.state_dict(), "best_model_mask_only.pth")

    print(f"Training done. Best val dice: {best_dice:.4f}")

    
    if len(test_ds) > 0 and Path("best_model_full.pth").is_file():
        model.load_state_dict(torch.load("best_model_full.pth", map_location=device))
        test_loss, test_dice, test_iou = validate(model, test_loader, device, mask_loss_fn)
        print(f"[test] loss={test_loss:.4f} dice={test_dice:.4f} iou={test_iou:.4f}")


if __name__ == "__main__":
    main()
