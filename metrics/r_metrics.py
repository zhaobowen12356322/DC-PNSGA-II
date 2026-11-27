"""Deb--Li R-metric preprocessing for post-hoc benchmark assessment.

The implementation follows Algorithm 1 and Algorithm 2 of Li and Deb's
COIN report 2016001.  Inputs must already be expressed in a common [0, 1]
objective normalization.  These routines are evaluation-only and must never
be passed to an optimizer.
"""

from __future__ import annotations

from typing import Dict, Mapping

import numpy as np
from pymoo.indicators.hv import HV
from pymoo.indicators.igd import IGD

from .indicators import unique_nondominated, unique_objective_rows


def _matrix(values, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or len(array) == 0 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a non-empty finite matrix")
    return array


def composite_prescreen(fronts: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Retain points not dominated by a point supplied by another arm.

    Algorithm 2 compares every set against the union of the other sets.  A
    point equal to one in another set is retained because Pareto dominance is
    strict in at least one objective.
    """

    names = list(fronts)
    clean = {name: unique_nondominated(_matrix(fronts[name], name)) for name in names}
    screened: Dict[str, np.ndarray] = {}
    for name in names:
        others = [clean[other] for other in names if other != name]
        if not others:
            screened[name] = clean[name].copy()
            continue
        comparison = np.vstack(others)
        keep = []
        for point in clean[name]:
            weakly_better = np.all(comparison <= point[None, :], axis=1)
            strictly_better = np.any(comparison < point[None, :], axis=1)
            keep.append(not bool(np.any(weakly_better & strictly_better)))
        retained = clean[name][np.asarray(keep, dtype=bool)]
        # The original procedure can empty a poor set.  Preserve that state;
        # callers assign the corresponding worst metric value explicitly.
        screened[name] = retained
    return screened


def _representative_by_centroid(front: np.ndarray) -> np.ndarray:
    centroid = np.mean(front, axis=0)
    return front[int(np.argmin(np.linalg.norm(front - centroid, axis=1)))]


def _translate(front: np.ndarray, reference: np.ndarray, worst: np.ndarray, delta: float):
    pivot = _representative_by_centroid(front)
    distance = np.linalg.norm(front - pivot, axis=1)
    trimmed = front[distance <= 0.5 * float(delta) + 1.0e-12]
    direction = worst - reference
    if np.any(direction <= 0.0):
        raise ValueError("worst point must be componentwise worse than the reference point")
    ratios = (pivot - reference) / direction
    k = int(np.argmax(ratios))
    iso = reference + ratios[k] * direction
    return trimmed + (iso - pivot), pivot, trimmed


def r_metric_values(
    screened_front: np.ndarray,
    reference_front: np.ndarray,
    reference_point: np.ndarray,
    *,
    delta: float = 0.2,
    worst_point: np.ndarray | None = None,
    hv_backend=None,
    reference_is_nondominated: bool = False,
) -> Dict[str, float]:
    """Compute R-HV and R-IGD for one already prescreened approximation.

    ``hv_backend`` swaps the exact hypervolume for an estimator when the
    objective count makes the exact computation unaffordable.
    """

    if not 0.0 < float(delta) <= 1.0:
        raise ValueError("delta must be in (0, 1]")
    # Evaluation generators can certify an immutable analytic PF once. Avoid
    # quadratic tolerance-deduplication of that same dense PF for every arm
    # and seed. The default remains defensive for arbitrary callers.
    reference_front = _matrix(reference_front, "reference_front")
    if not reference_is_nondominated:
        reference_front = unique_nondominated(reference_front)
    reference = np.asarray(reference_point, dtype=float).reshape(-1)
    if reference.shape != (reference_front.shape[1],):
        raise ValueError("reference point dimension differs from the objective space")
    worst = reference + 2.0 if worst_point is None else np.asarray(worst_point, dtype=float)
    worst = worst.reshape(-1)
    front = np.asarray(screened_front, dtype=float)
    if front.ndim != 2 or front.shape[1:] != reference_front.shape[1:]:
        raise ValueError("screened front dimension differs from the reference front")
    if len(front) == 0:
        return {"R_HV": 0.0, "R_IGD": float("inf"), "R_retained": 0}

    front = unique_objective_rows(front)
    translated, _, trimmed = _translate(front, reference, worst, float(delta))

    # R-IGD uses the true-front point closest to z^r as pivot and retains the
    # true-front points within Delta/2.  It is not translated.
    true_pivot = reference_front[
        int(np.argmin(np.linalg.norm(reference_front - reference, axis=1)))
    ]
    local_reference = reference_front[
        np.linalg.norm(reference_front - true_pivot, axis=1)
        <= 0.5 * float(delta) + 1.0e-12
    ]
    if len(local_reference) == 0:
        local_reference = true_pivot.reshape(1, -1)

    valid = np.all(translated < worst[None, :], axis=1)
    if not np.any(valid):
        r_hv = 0.0
    elif hv_backend is not None:
        r_hv = float(hv_backend(translated[valid], worst))
    else:
        r_hv = float(HV(ref_point=worst).do(translated[valid]))
    r_igd = float(IGD(local_reference).do(translated))
    return {"R_HV": r_hv, "R_IGD": r_igd, "R_retained": int(len(trimmed))}


def evaluate_r_metric_comparison(
    fronts: Mapping[str, np.ndarray],
    reference_front: np.ndarray,
    reference_point: np.ndarray,
    *,
    delta: float = 0.2,
    worst_point: np.ndarray | None = None,
    hv_backend=None,
    reference_is_nondominated: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Prescreen a comparison family and evaluate every arm's R-metrics."""

    screened = composite_prescreen(fronts)
    return {
        name: r_metric_values(
            screened[name],
            reference_front,
            reference_point,
            delta=delta,
            worst_point=worst_point,
            hv_backend=hv_backend,
            reference_is_nondominated=reference_is_nondominated,
        )
        for name in fronts
    }
