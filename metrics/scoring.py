"""Matched front scoring, including the fixed paper hypervolume estimator."""

from functools import lru_cache

import moocore
import numpy as np
from numba import njit

from .indicators import ROI_SPACING_DEGENERATE, evaluate_metrics, unique_nondominated
from .r_metrics import composite_prescreen, r_metric_values


@lru_cache(maxsize=16)
def _physical_samples(reference):
    return np.random.default_rng(12345).random((200_000, len(reference))) * np.asarray(reference)


@njit(cache=False)
def _dominated_count(points, samples):
    total = 0
    for i in range(len(samples)):
        for p in range(len(points)):
            for j in range(points.shape[1]):
                if points[p, j] > samples[i, j]:
                    break
            else:
                total += 1
                break
    return total


def monte_carlo(points, reference):
    """Estimate HV using the frozen number, seed and box of uniform samples."""
    points = points[np.all(points < reference, axis=1)]
    if not len(points):
        return 0.0
    order = np.argsort(-np.prod(reference - np.maximum(0, points), axis=1), kind="stable")
    samples = _physical_samples(tuple(reference))
    return float(np.prod(reference)) * _dominated_count(points[order], samples) / float(len(samples))


def native_igd(front, ref):
    if not len(front):
        return dict(ROI_IGD_plus=np.inf, Global_IGD_plus=np.inf, front_size=0, ROI_count=0)
    normalized = ref.normalize_global(front)
    return dict(
        ROI_IGD_plus=moocore.igd_plus(normalized, ref.normalize_global(ref.roi_front)),
        Global_IGD_plus=moocore.igd_plus(normalized, ref.normalize_global(ref.global_front)),
        front_size=len(front), ROI_count=int(ref.roi_mask(front).sum()),
    )


def score_fronts(fronts, ref, *, r_metrics=True, r_fronts=None, igd_only=False):
    if igd_only:
        return {arm: native_igd(F, ref) for arm, F in fronts.items()}
    hv = monte_carlo if ref.global_front.shape[1] > 3 else None
    result = {}
    for arm, F in fronts.items():
        record = (evaluate_metrics(F, ref, hv_backend=hv) if len(F) else
                  dict(ROI_HV=0., Global_HV=0., ROI_IGD_plus=np.inf, Global_IGD_plus=np.inf,
                       ROI_Spacing=ROI_SPACING_DEGENERATE))
        result[arm] = dict(**record, ROI_count=int(ref.roi_mask(F).sum()) if len(F) else 0)
    if r_metrics:
        eligible = fronts if r_fronts is None else r_fronts
        screened = composite_prescreen({arm: ref.normalize_global(F) for arm, F in eligible.items() if len(F)})
        r_reference = unique_nondominated(ref.normalize_global(ref.global_front))
        center = ref.centers.ravel()
        for arm, row in result.items():
            row.update(r_metric_values(
                screened.get(arm, np.empty((0, len(center)))), r_reference, center,
                delta=.2, hv_backend=hv, reference_is_nondominated=True,
            ))
    return result
