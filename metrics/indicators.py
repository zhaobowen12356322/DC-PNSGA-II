"""Post-hoc metrics with a hard boundary from optimizer normalization.

These indicators are directional adaptations, not aliases for Li--Deb's
R-metric.  The ROI is frozen from a dense evaluation Pareto front.  Algorithms
never receive this object or its reference subsets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting


METRIC_COLUMNS = (
    "ROI_HV",
    "ROI_IGD_plus",
    "Global_HV",
    "Global_IGD_plus",
    "ROI_Spacing",
)

OBJECTIVE_DUPLICATE_RTOL = 1.0e-10
OBJECTIVE_DUPLICATE_ATOL = 1.0e-12

# Nondegenerate roi_spacing values are strictly below 3 (see the proof below),
# so this value is worse than any nondegenerate value and marks the degenerate
# case where fewer than two ROI solutions exist.
ROI_SPACING_DEGENERATE = 3.0


def compute_ref_fmin_fext(F_reference: np.ndarray):
    """Frozen evaluation-only hyperplane parameters for legacy plots.

    This helper intentionally lives in the metrics module.  It must not be
    used to initialise a selector or survival operator.
    """
    F = _finite_2d(F_reference, "evaluation reference front")
    fmin = np.min(F, axis=0)
    shifted = np.maximum(F - fmin, 0.0)
    fext = np.empty(F.shape[1], dtype=float)
    for k in range(F.shape[1]):
        direction = np.full(F.shape[1], 1.0e-6, dtype=float)
        direction[k] = 1.0
        idx = int(np.argmin(np.max(shifted / direction, axis=1)))
        fext[k] = shifted[idx, k]
    fext = np.where(fext > 1.0e-12, fext, np.max(shifted, axis=0))
    return fmin, np.maximum(fext, 1.0e-12)


def map_to_v_with_ref(F: np.ndarray, fmin: np.ndarray, fext: np.ndarray) -> np.ndarray:
    """Evaluation-only projection using explicitly frozen parameters."""
    F = _finite_2d(F, "evaluation objectives")
    fmin = np.asarray(fmin, dtype=float)
    fext = np.asarray(fext, dtype=float)
    normalised = np.maximum(F - fmin, 0.0) / np.maximum(fext, 1.0e-12)
    sums = np.sum(normalised, axis=1, keepdims=True)
    return np.divide(
        normalised,
        sums,
        out=np.full_like(normalised, 1.0 / F.shape[1]),
        where=sums > 1.0e-12,
    )


def _finite_2d(F: np.ndarray, name: str) -> np.ndarray:
    F = np.asarray(F, dtype=float)
    if F.ndim != 2 or len(F) == 0 or not np.all(np.isfinite(F)):
        raise ValueError(f"{name} must be a non-empty finite matrix")
    return F


def unique_objective_rows(
    F: np.ndarray,
    *,
    rtol: float = OBJECTIVE_DUPLICATE_RTOL,
    atol: float = OBJECTIVE_DUPLICATE_ATOL,
) -> np.ndarray:
    """Remove duplicate objective rows with a deterministic numeric tolerance.

    The first occurrence is retained.  Exact duplicates are removed first so
    that the tolerance pass stays inexpensive for populations containing many
    repeated objective vectors.
    """

    values = np.asarray(F, dtype=float)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("objective rows must be a finite matrix")
    if len(values) <= 1:
        return values.copy()

    _, exact_indices = np.unique(values, axis=0, return_index=True)
    values = values[np.sort(exact_indices)]
    if len(values) <= 1:
        return values.copy()

    kept = []
    for row in values:
        if kept:
            previous = np.asarray(kept, dtype=float)
            tolerance = float(atol) + float(rtol) * np.maximum(
                np.abs(previous), np.abs(row)[None, :]
            )
            if np.any(np.all(np.abs(previous - row[None, :]) <= tolerance, axis=1)):
                continue
        kept.append(row.copy())
    return np.asarray(kept, dtype=float)


def _nd(F: np.ndarray) -> np.ndarray:
    values = unique_objective_rows(F)
    indices = NonDominatedSorting().do(values, only_non_dominated_front=True)
    return values[np.asarray(indices, dtype=int)]


def unique_nondominated(F: np.ndarray) -> np.ndarray:
    """Return the tolerance-unique nondominated objective approximation."""

    return _nd(_finite_2d(F, "objective approximation"))


@dataclass(frozen=True)
class EvaluationReference:
    global_front: np.ndarray
    roi_front: np.ndarray
    ideal: np.ndarray
    nadir: np.ndarray
    roi_ideal: np.ndarray
    roi_nadir: np.ndarray
    centers: np.ndarray
    spreads: np.ndarray
    roi_grade_threshold: float
    hv_reference: np.ndarray

    @classmethod
    def build(
        cls,
        reference_front: np.ndarray,
        centers,
        spreads,
        *,
        roi_fraction: float = 0.1,
        hv_margin: float = 0.1,
    ) -> "EvaluationReference":
        if not 0.0 < roi_fraction <= 1.0:
            raise ValueError("roi_fraction must be in (0, 1]")
        front = _nd(_finite_2d(reference_front, "reference_front"))
        centers = _finite_2d(centers, "centers")
        spreads = _finite_2d(spreads, "spreads")
        if centers.shape != spreads.shape or centers.shape[1] != front.shape[1]:
            raise ValueError("preference arrays and reference front dimensions differ")
        ideal, nadir = np.min(front, axis=0), np.max(front, axis=0)
        scale = np.maximum(nadir - ideal, 1.0e-12)
        norm = (front - ideal) / scale
        sums = np.sum(norm, axis=1, keepdims=True)
        V = np.divide(
            norm,
            sums,
            out=np.full_like(norm, 1.0 / front.shape[1]),
            where=sums > 1.0e-12,
        )
        diff = (V[:, None, :] - centers[None, :, :]) / spreads[None, :, :]
        grades = np.max(np.exp(-np.sum(diff * diff, axis=2)), axis=1)
        count = max(front.shape[1] + 1, int(np.ceil(roi_fraction * len(front))))
        order = np.argsort(-grades, kind="mergesort")
        roi = front[order[:count]]
        threshold = float(grades[order[count - 1]])
        roi_ideal, roi_nadir = np.min(roi, axis=0), np.max(roi, axis=0)
        return cls(
            global_front=front,
            roi_front=roi,
            ideal=ideal,
            nadir=nadir,
            roi_ideal=roi_ideal,
            roi_nadir=roi_nadir,
            centers=centers,
            spreads=spreads,
            roi_grade_threshold=threshold,
            hv_reference=np.full(front.shape[1], 1.0 + float(hv_margin)),
        )

    @property
    def scale(self) -> np.ndarray:
        return np.maximum(self.nadir - self.ideal, 1.0e-12)

    @property
    def roi_scale(self) -> np.ndarray:
        return np.maximum(self.roi_nadir - self.roi_ideal, 1.0e-12)

    def normalize_global(self, F: np.ndarray) -> np.ndarray:
        return (np.asarray(F, dtype=float) - self.ideal) / self.scale

    def normalize_roi(self, F: np.ndarray) -> np.ndarray:
        return (np.asarray(F, dtype=float) - self.roi_ideal) / self.roi_scale

    def preference_grade(self, F: np.ndarray) -> np.ndarray:
        norm = self.normalize_global(F)
        sums = np.sum(np.maximum(norm, 0.0), axis=1, keepdims=True)
        V = np.divide(
            np.maximum(norm, 0.0),
            sums,
            out=np.full_like(norm, 1.0 / norm.shape[1]),
            where=sums > 1.0e-12,
        )
        diff = (V[:, None, :] - self.centers[None, :, :]) / self.spreads[None, :, :]
        return np.max(np.exp(-np.sum(diff * diff, axis=2)), axis=1)

    def roi_mask(self, F: np.ndarray) -> np.ndarray:
        return self.preference_grade(F) >= self.roi_grade_threshold - 1.0e-12


def _hypervolume(F: np.ndarray, reference: np.ndarray, hv_backend=None) -> float:
    """Dominated volume; ``hv_backend`` swaps in an estimator for large m.

    Exact hypervolume is unaffordable beyond roughly four objectives, so the
    wide benchmark passes a Monte Carlo estimator here.  The default keeps the
    exact computation used for every previously reported result.
    """
    if len(F) == 0:
        return 0.0
    F = _nd(np.asarray(F, dtype=float))
    valid = np.all(F < reference[None, :], axis=1)
    if not np.any(valid):
        return 0.0
    if hv_backend is not None:
        return float(hv_backend(F[valid], reference))
    return float(HV(ref_point=reference).do(F[valid]))


def roi_spacing(F_roi_local: np.ndarray, reference_roi_local: np.ndarray) -> float:
    """Reference-conditioned generalized ROI spread Delta (lower is better).

    Schott spacing alone can award zero to two equally spaced points.  This
    directional adaptation adds (i) distances to the fixed ROI objective
    boundary anchors and (ii) a density mismatch against the frozen ROI
    reference front.  It therefore measures coverage as well as regularity.
    The reference is evaluation-only and is never visible to an optimizer.

    Range.  For n >= 2, nonnegative nearest-neighbour distances give
    G = sum|d_i - mean_d| <= 2(n-1)*mean_d, and
    D = n*|mean_d - ref_d| <= n*(mean_d + ref_d).  Set
    B = E + n*mean_d + n*ref_d.  For B > 0, these bounds give

        Delta <= (E + (3n - 2)*mean_d + n*ref_d) / B < 3.

    The strict inequality follows because three times B minus the upper
    numerator is 2*(E + mean_d + n*ref_d) > 0.  This assumes a finite ROI
    reference front with at least two distinct nondominated points.  After
    duplicate removal, n >= 2 implies mean_d > 0, so B cannot vanish for
    valid inputs.  Formally, B = 0 also forces E = G = D = 0; the theoretical
    ratio is defined as zero in this otherwise undefined 0/0 case.  Adding
    1e-12 to the denominator protects the numerical computation and can
    only decrease a nonnegative ratio.  Fewer than two retained ROI points
    are handled first by returning ROI_SPACING_DEGENERATE = 3.0.

    The bound is strict, so the degenerate value is worse than every
    nondegenerate value.  Returning 1.0 here (the previous behaviour) was not a
    worst case: attainable values above 1 exist, which let a run holding no
    usable ROI solution outrank a run whose ROI solutions are merely poorly
    spread.
    """
    F = np.asarray(F_roi_local, dtype=float)
    R = _nd(_finite_2d(reference_roi_local, "local ROI reference front"))
    if len(F) < 2:
        return ROI_SPACING_DEGENERATE
    F = _nd(F)
    if len(F) < 2:
        return ROI_SPACING_DEGENERATE

    distances = np.linalg.norm(F[:, None, :] - F[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    nearest = np.min(distances, axis=1)
    mean_nearest = float(np.mean(nearest))

    reference_distances = np.linalg.norm(
        R[:, None, :] - R[None, :, :], axis=2
    )
    np.fill_diagonal(reference_distances, np.inf)
    reference_spacing = float(np.mean(np.min(reference_distances, axis=1)))

    anchor_indices = []
    for objective in range(R.shape[1]):
        anchor_indices.extend(
            [int(np.argmin(R[:, objective])), int(np.argmax(R[:, objective]))]
        )
    anchors = R[np.unique(np.asarray(anchor_indices, dtype=int))]
    boundary_gap = float(
        np.sum(np.min(np.linalg.norm(anchors[:, None, :] - F[None, :, :], axis=2), axis=1))
    )
    regularity_gap = float(np.sum(np.abs(nearest - mean_nearest)))
    density_gap = float(len(F) * abs(mean_nearest - reference_spacing))
    denominator = (
        boundary_gap
        + len(F) * mean_nearest
        + len(F) * reference_spacing
        + 1.0e-12
    )
    return float((boundary_gap + regularity_gap + density_gap) / denominator)


def evaluate_metrics(
    F: np.ndarray,
    reference: EvaluationReference,
    *,
    hv_backend=None,
) -> Dict[str, float]:
    F = _nd(_finite_2d(F, "approximation front"))
    global_norm = reference.normalize_global(F)
    # Numerical protection at the analytically known ideal point only; no HV
    # ratio and no upper clipping are used for the global indicator.
    global_hv_points = np.maximum(global_norm, 0.0)
    global_ref_norm = reference.normalize_global(reference.global_front)

    roi_mask = reference.roi_mask(F)
    F_roi = F[roi_mask]
    if len(F_roi):
        roi_local = reference.normalize_roi(F_roi)
        # ROI-HV is the dominated volume inside a fixed local attainment box.
        # Clipping to the box prevents far-away/global points inflating it.
        roi_hv_points = np.clip(roi_local, 0.0, reference.hv_reference)
    else:
        roi_local = np.empty((0, F.shape[1]))
        roi_hv_points = roi_local

    roi_ref_global = reference.normalize_global(reference.roi_front)
    roi_ref_local = reference.normalize_roi(reference.roi_front)
    values = {
        "ROI_HV": _hypervolume(roi_hv_points, reference.hv_reference, hv_backend),
        "ROI_IGD_plus": float(IGDPlus(roi_ref_global).do(global_norm)),
        "Global_HV": _hypervolume(global_hv_points, reference.hv_reference, hv_backend),
        "Global_IGD_plus": float(IGDPlus(global_ref_norm).do(global_norm)),
        "ROI_Spacing": roi_spacing(roi_local, roi_ref_local),
    }
    return {column: float(values[column]) for column in METRIC_COLUMNS}
