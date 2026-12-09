# RNFL
Graph-Refined Segmentation and Localized Evidence Aggregation for Retinal Nerve Fiber Layer Defect Detection

## Pipeline

| Stage | Module | Summary |
|---|---|---|
| 1. Preprocessing | `rnfl_verification/preprocessing.py` | Illumination correction (low-frequency background removal, fixed intensity rescaling), unsupervised dark-vessel mask with morphological refinement, retinal field mask, optic-disc centre/radius and laterality estimate. |
| 2. Biomarker extraction | `rnfl_verification/biomarkers.py` | Reflectance, contrast, texture (LBP), fiber orientation/coherence (structure tensor, Gabor), and continuity (disc-centred polar profiles at 1.3, 2.0, 2.7 and 3.5 disc radii) measured in the patch, region, relative-to-ring and polar frames. Relative values use `(region − ring) / (|ring| + η)`. Unavailable measurements are kept as `NaN`. |
| 3. Sliding Top-5 | `rnfl_verification/sliding_top5.py` | 64×64 windows, stride 32, over the detected region; windows with non-zero overlap are ranked by ascending narrow-ring relative reflectance (ties: overlap, then grid position); the five highest-ranked windows are aggregated with an element-wise, NaN-aware median. Several regions in one image are combined with a second element-wise median. |
| 4. Verification | `rnfl_verification/verifier.py` | XGBoost (binary logistic, `hist`, 100 trees, depth 3, learning rate 0.05, subsample 0.8, colsample 0.8, min child weight 1, λ = 1, `scale_pos_weight` = negatives/positives). A region is an RNFL defect when `p ≥ 0.5`. |
| 5. Explainability | `rnfl_verification/explain.py` | TreeSHAP (XGBoost `pred_contribs`) per-sample attributions and global mean |SHAP| importance. |
| Training samples | `rnfl_verification/training_samples.py`, `transplant.py`, `annotations.py` | Defect-positive samples from expert RNFL annotations; defect-negative samples by lesion-mask transplantation onto healthy photographs at the laterality-adjusted, disc-radius-scaled anatomical pose. |

`FEATURE_COLUMNS` in `biomarkers.py` is the exact, ordered biomarker vector
consumed by the classifier.
