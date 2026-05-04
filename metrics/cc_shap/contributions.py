from __future__ import annotations
import logging
import numpy as np
from numpy.typing import NDArray
logger = logging.getLogger(__name__)

def normalize_contributions(phi: NDArray[np.float64]) -> NDArray[np.float64]:
    if phi.ndim == 1:
        abs_sum = np.abs(phi).sum()
        if abs_sum < 1e-12:
            logger.warning('All SHAP values are near-zero (abs_sum=%.2e). This means no input token has measurable contribution. Returning zero contribution vector.', abs_sum)
            return np.zeros_like(phi)
        return phi / abs_sum
    abs_sums = np.abs(phi).sum(axis=0)
    zero_cols = (abs_sums < 1e-12).sum()
    if zero_cols > 0:
        logger.warning('%d of %d output tokens have near-zero SHAP values (no measurable input contribution). These will contribute zero to the averaged contribution vector.', zero_cols, phi.shape[1])
    safe_sums = np.where(abs_sums < 1e-12, 1.0, abs_sums)
    ratios = phi / safe_sums[None, :]
    return ratios.mean(axis=1)
