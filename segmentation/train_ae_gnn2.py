

import json
import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model_ae_gnn2 import SkipGNNDualDecoderAutoencoder, get_checkpoint_paths
from train import (
    DEFAULT_INPUT_PREFIX,
    CombinedMaskLoss,
    RNFLDataset,
    get_recon_weight,
    list_paired_paths,
    split_paths,
    train_one_epoch,
    validate,
)


def _env_int(name, default):
    
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name, default):
    
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_bool(name, default):
    
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")



DEFAULT_SPLIT_JSON = Path(__file__).resolve().parent / "split.json"
SPLIT_KEYS = ("train", "val", "test")


def _sample_id_from_path(path, prefix):
    
    stem = Path(path).stem
    if prefix and stem.lower().startswith(prefix.lower()):
        return stem[len(prefix):]
    return stem



def load_split_json(split_path):
    
    split_path = Path(split_path)
    if not split_path.is_file():
        raise FileNotFoundError(f"Split file not found: {split_path}")

    with open(split_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"{split_path}: expected a JSON object with keys {SPLIT_KEYS}")

    split = {}
    for key in SPLIT_KEYS:
        ids = raw.get(key, [])
        if not isinstance(ids, list):
            raise ValueError(f"{split_path}: '{key}' must be a list of sample ids")
        split[key] = [str(i) for i in ids]

    
    seen = {}
    for key in SPLIT_KEYS:
        for sid in split[key]:
            if sid in seen and seen[sid] != key:
                raise ValueError(
                    f"{split_path}: sample id '{sid}' appears in both "
                    f"'{seen[sid]}' and '{key}'"
                )
            seen[sid] = key

    return split



def split_paths_from_json(image_paths, mask_paths, split_path, input_prefix=None,
                          strict=False):
    
    if len(image_paths) != len(mask_paths):
        raise ValueError("image_paths and mask_paths must have the same length")

    if input_prefix is None:
        input_prefix = os.getenv("RNFL_INPUT_PREFIX", DEFAULT_INPUT_PREFIX)

    by_id = {
        _sample_id_from_path(img, input_prefix): (img, msk)
        for img, msk in zip(image_paths, mask_paths)
    }

    split_ids = load_split_json(split_path)
    result = {}
    missing = []
    for key in SPLIT_KEYS:
        imgs, msks = [], []
        for sid in split_ids[key]:
            pair = by_id.get(sid)
            if pair is None:
                missing.append(sid)
                continue
            imgs.append(pair[0])
            msks.append(pair[1])
        result[key] = (imgs, msks)

    if missing:
        msg = (f"{len(missing)} id(s) listed in {split_path} have no matching "
               f"image/mask pair on disk: {missing[:5]}{' ...' if len(missing) > 5 else ''}")
        if strict:
            raise ValueError(msg)
        print(f"[split] WARNING: {msg}")

    listed = set().union(*(set(v) for v in split_ids.values()))
    unlisted = sorted(set(by_id) - listed)
    if unlisted:
        print(f"[split] {len(unlisted)} discovered pair(s) are not referenced by "
              f"{split_path} and will be ignored: {unlisted[:5]}"
              f"{' ...' if len(unlisted) > 5 else ''}")

    if not result["train"][0]:
        raise ValueError(f"Split file {split_path} yielded an empty training set")

    return result



def resolve_splits(image_paths, mask_paths):
    
    split_path = Path(os.getenv("RNFL_SPLIT_JSON") or DEFAULT_SPLIT_JSON)
    strict = _env_bool("RNFL_SPLIT_JSON_STRICT", False)

    if split_path.is_file():
        splits = split_paths_from_json(image_paths, mask_paths, split_path, strict=strict)
        print(f"[split] using fixed split from {split_path}")
        return splits, str(split_path)

    print(f"[split] WARNING: split file {split_path} not found; falling back to the "
          f"seeded 60/30/10 random split (RNFL_SPLIT_SEED)")
    return split_paths(image_paths, mask_paths), "random"


def _gnn_config():
    
    return {
        "gnn_layers": _env_int("RNFL_AE_GNN2_LAYERS", 1),
        "gnn_heads": _env_int("RNFL_AE_GNN2_HEADS", 4),
        "gnn_knn": _env_int("RNFL_AE_GNN2_KNN", 8),
        "refine_s5": _env_bool("RNFL_AE_GNN2_REFINE_S5", True),
        "refine_s4": _env_bool("RNFL_AE_GNN2_REFINE_S4", True),
    }



def build_model(device, use_skip_gnn=True):
    
    cfg = _gnn_config()
    model = SkipGNNDualDecoderAutoencoder(
        in_ch=1,
        base_ch=32,
        latent_ch=256,
        mask_use_skips=True,
        use_skip_gnn=use_skip_gnn,
        refine_s5=cfg["refine_s5"],
        refine_s4=cfg["refine_s4"],
        gnn_layers=cfg["gnn_layers"],
        gnn_heads=cfg["gnn_heads"],
        gnn_knn=cfg["gnn_knn"],
        input_size=512,
    ).to(device)

    init_ckpt = os.getenv("RNFL_AE_GNN2_INIT_CKPT")
    if init_ckpt and os.path.isfile(init_ckpt):
        state = torch.load(init_ckpt, map_location=device)
        result = model.load_baseline_state_dict(state, strict=False)
        print(f"[init] warm-started from {init_ckpt} "
              f"(missing={len(result.missing_keys)}, unexpected={len(result.unexpected_keys)})")
    elif init_ckpt:
        print(f"[init] WARNING: RNFL_AE_GNN2_INIT_CKPT={init_ckpt} not found; training from scratch")

    return model



def main():
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = get_checkpoint_paths()          
    print(f"[output] all Option B (skip-GNN) artifacts -> {paths['dir']}")

    model = build_model(device)
    cfg = _gnn_config()

    n_total = sum(p.numel() for p in model.parameters())
    n_gnn = sum(p.numel() for p in model.gnn_parameters())
    print(f"[model] params={n_total/1e6:.2f}M (skip GNN={n_gnn/1e6:.2f}M) | "
          f"layers={cfg['gnn_layers']} heads={cfg['gnn_heads']} knn={cfg['gnn_knn']} "
          f"refine_s5={cfg['refine_s5']} refine_s4={cfg['refine_s4']}")

    
    image_paths, mask_paths = list_paired_paths()
    splits, split_source = resolve_splits(image_paths, mask_paths)
    (train_imgs, train_masks) = splits["train"]
    (val_imgs, val_masks) = splits["val"]
    (test_imgs, test_masks) = splits["test"]

    print(f"[dataset] {len(image_paths)} pairs found "
          f"(train={len(train_imgs)}, val={len(val_imgs)}, test={len(test_imgs)})")

    batch_size = _env_int("RNFL_AE_GNN2_BATCH_SIZE", 4)
    train_ds = RNFLDataset(green_clahe_paths=train_imgs, mask_paths=train_masks)
    val_ds = RNFLDataset(green_clahe_paths=val_imgs, mask_paths=val_masks)
    test_ds = RNFLDataset(green_clahe_paths=test_imgs, mask_paths=test_masks)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=2, pin_memory=True)

    
    
    lr = _env_float("RNFL_AE_GNN2_LR", 1e-4)
    gnn_lr = _env_float("RNFL_AE_GNN2_GNN_LR", 3e-5)
    param_groups = [{"params": list(model.backbone_parameters()), "lr": lr}]
    gnn_params = list(model.gnn_parameters())
    if gnn_params:
        param_groups.append({"params": gnn_params, "lr": gnn_lr})

    total_epochs = _env_int("RNFL_AE_GNN2_EPOCHS", 100)
    optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)

    recon_loss_fn = nn.L1Loss()
    mask_loss_fn = CombinedMaskLoss(bce_weight=0.5, dice_weight=0.5)

    history = []
    best_dice = 0.0

    for epoch in range(total_epochs):
        train_metrics, w_recon = train_one_epoch(
            model, train_loader, optimizer, device, epoch, total_epochs,
            recon_loss_fn, mask_loss_fn,
        )
        val_loss, val_dice, val_iou = validate(model, val_loader, device, mask_loss_fn)
        scheduler.step()

        
        
        gates = _gate_values(model)

        print(f"Epoch {epoch+1}/{total_epochs} | "
              f"w_recon={w_recon:.3f} | "
              f"train_total={train_metrics['total']:.4f} "
              f"(recon={train_metrics['recon']:.4f}, mask={train_metrics['mask']:.4f}) | "
              f"val_loss={val_loss:.4f} val_dice={val_dice:.4f} val_iou={val_iou:.4f} | "
              f"gates={_fmt_gates(gates)}")

        history.append({
            "epoch": epoch + 1,
            "w_recon": w_recon,
            "train_total": train_metrics["total"],
            "train_recon": train_metrics["recon"],
            "train_mask": train_metrics["mask"],
            "val_loss": val_loss,
            "val_dice": val_dice,
            "val_iou": val_iou,
            "gates": gates,
        })

        
        torch.save(model.state_dict(), paths["last"])
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), paths["full"])
            
            
            torch.save(model.export_mask_only().state_dict(), paths["mask_only"])

    print(f"Training done. Best val dice: {best_dice:.4f}")

    
    test_metrics = None
    if len(test_ds) > 0 and paths["full"].is_file():
        model.load_state_dict(torch.load(paths["full"], map_location=device))
        test_loss, test_dice, test_iou = validate(model, test_loader, device, mask_loss_fn)
        test_metrics = {"loss": test_loss, "dice": test_dice, "iou": test_iou}
        print(f"[test] loss={test_loss:.4f} dice={test_dice:.4f} iou={test_iou:.4f}")

    
    
    log_path = paths["dir"] / "training_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "variant": "ae_gnn_skip",
                "epochs": total_epochs,
                "batch_size": batch_size,
                "lr": lr,
                "gnn_lr": gnn_lr,
                "gnn_layers": cfg["gnn_layers"],
                "gnn_heads": cfg["gnn_heads"],
                "gnn_knn": cfg["gnn_knn"],
                "refine_s5": cfg["refine_s5"],
                "refine_s4": cfg["refine_s4"],
                "params_total": n_total,
                "params_gnn": n_gnn,
                "split_source": split_source,
                "split_sizes": {
                    "train": len(train_imgs),
                    "val": len(val_imgs),
                    "test": len(test_imgs),
                },
                "recon_weight_start": get_recon_weight(0, total_epochs),
                "best_val_dice": best_dice,
                "history": history,
                "test": test_metrics,
                "checkpoints": {k: str(v) for k, v in paths.items()},
            },
            f,
            indent=2,
        )
    print(f"[output] run log written to {log_path}")


def _gate_values(model):
    
    gates = {}
    decoder = model.mask_decoder
    for name, module in (("s5", decoder.skip_gnn_s5), ("s4", decoder.skip_gnn_s4)):
        if module is not None:
            gates[name] = float(torch.tanh(module.gate.detach()).item())
    return gates


def _fmt_gates(gates):
    
    if not gates:
        return "n/a"
    return " ".join(f"{k}={v:+.3f}" for k, v in gates.items())


if __name__ == "__main__":
    main()
