"""Probability-guided RNFL defect verification.

Pipeline stages (see README.md):

1. ``preprocessing``     - illumination correction, vessel exclusion, optic-disc estimate
2. ``biomarkers``        - image-derived biomarkers in patch / region / relative / polar frames
3. ``sliding_top5``      - 64x64 sliding windows, Top-5 selection, median aggregation
4. ``verifier``          - XGBoost RNFL-defect verifier
5. ``explain``           - TreeSHAP feature attributions
6. ``training_samples``  - defect-positive and lesion-mask-transplanted negative samples
"""

from .biomarkers import FEATURE_COLUMNS
from .sliding_top5 import RANK_FEATURE, STRIDE, TOP_K, WINDOW_SIZE, image_feature_vector
from .verifier import PROBABILITY_THRESHOLD, load_verifier, predict_probability

__all__ = [
    "FEATURE_COLUMNS", "RANK_FEATURE", "STRIDE", "TOP_K", "WINDOW_SIZE",
    "image_feature_vector", "PROBABILITY_THRESHOLD", "load_verifier", "predict_probability",
]
