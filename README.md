# RNFL
Graph-Refined Segmentation and Localized Evidence Aggregation for Retinal Nerve Fiber Layer Defect Detection

## Pipeline summary

| Stage | Part | Method |
|---|---|---|
| Disc localisation | 1 | U-Net disc mask; temporal side from disc-half brightness |
| Temporal crop | 1 | 768x768 crop beside the disc (inferior / superior), resized to 512x512 |
| Pre-processing | 1 | green-channel CLAHE (clip 2.0, 8x8 tiles) |
| RNFL segmentation | 1 | skip-GNN dual-decoder autoencoder; mask = probability >= 0.5 |
| Biomarkers | 2 | illumination correction, vessel mask, 37 biomarkers per 64x64 window (stride 32) |
| Sliding Top-5 | 2 | keep 5 windows with lowest ring-relative reflectance, NaN-aware median |
| Verification | 2 | XGBoost (depth 3, 100 trees), threshold 0.5; empty mask -> Healthy |
| Explanation | 2 | exact TreeSHAP per prediction |
