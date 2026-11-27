"""Preference geometry used by all P-NSGA-II variants.

This module implements Eqs. (2)--(6) of the 2014 NSGA-II-PH paper in the
minimisation convention used by pymoo.  The hyperplane is estimated only from
objective vectors observed by the optimizer.  No evaluation Pareto front or
ROI reference set can enter this object.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting


def _as_2d(values: Iterable[Iterable[float]], name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty two-dimensional array")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinity")
    return array


@dataclass
class HyperplaneState:
    ideal: np.ndarray
    extreme_scale: np.ndarray
    extreme_vectors: np.ndarray
    revision: int


class DynamicHyperplane:
    """Online, optimizer-only normalisation and simplex projection.

    The active PNSGA2 implementations leave ``freeze_after_first`` false.
    ``history_mode='archive'`` uses all optimizer-observed non-dominated
    vectors, ``'current'`` rebuilds the state from the current optimizer
    population, and ``'bounded_archive'`` keeps the best-so-far ideal while
    bounding historical scales by the current-population geometry.
    """

    def __init__(
        self,
        n_obj: Optional[int] = None,
        *,
        freeze_after_first: bool = False,
        history_mode: str = "archive",
        scale_ratio_limit: float = 2.0,
        archive_size: int = 5000,
        eps: float = 1.0e-12,
    ) -> None:
        if history_mode not in {"archive", "current", "bounded_archive"}:
            raise ValueError(
                "history_mode must be 'archive', 'current', or 'bounded_archive'"
            )
        if scale_ratio_limit < 1.0:
            raise ValueError("scale_ratio_limit must be at least one")
        self.n_obj = n_obj
        self.freeze_after_first = bool(freeze_after_first)
        self.history_mode = history_mode
        self.scale_ratio_limit = float(scale_ratio_limit)
        self.archive_size = int(archive_size)
        self.eps = float(eps)
        self._archive: Optional[np.ndarray] = None
        self._state: Optional[HyperplaneState] = None

    @property
    def state(self) -> HyperplaneState:
        if self._state is None:
            raise RuntimeError("the hyperplane has not observed an optimizer population")
        return self._state

    @property
    def revision(self) -> int:
        return 0 if self._state is None else self._state.revision

    def _validate_objectives(self, F: np.ndarray) -> np.ndarray:
        F = np.asarray(F, dtype=float)
        if F.ndim != 2 or len(F) == 0:
            raise ValueError("F must be a non-empty (n, m) objective matrix")
        if not np.all(np.isfinite(F)):
            raise ValueError("F contains NaN or infinity")
        if self.n_obj is None:
            self.n_obj = int(F.shape[1])
        elif F.shape[1] != self.n_obj:
            raise ValueError(f"expected {self.n_obj} objectives, got {F.shape[1]}")
        return F

    def _update_archive(self, F: np.ndarray) -> np.ndarray:
        if self.history_mode == "current":
            merged = F
        elif self._archive is None:
            merged = F
        else:
            merged = np.vstack((self._archive, F))
        merged = np.unique(merged, axis=0)
        nd = NonDominatedSorting().do(merged, only_non_dominated_front=True)
        archive = merged[np.asarray(nd, dtype=int)]
        if len(archive) > self.archive_size:
            # Deterministic thinning preserves the current objective extremes.
            order = np.lexsort(archive.T[::-1])
            keep = np.linspace(0, len(order) - 1, self.archive_size).round().astype(int)
            archive = archive[order[keep]]
        self._archive = archive
        return archive

    def observe(self, F: np.ndarray) -> HyperplaneState:
        F = self._validate_objectives(F)
        if self.freeze_after_first and self._state is not None:
            return self._state

        archive = self._update_archive(F)
        ideal = np.min(archive, axis=0)
        shifted = np.maximum(archive - ideal, 0.0)
        m = shifted.shape[1]
        extremes = np.empty((m, m), dtype=float)
        scales = np.empty(m, dtype=float)

        # ASF direction d_k: d_k[k]=1 and all other entries=1e-6.
        for k in range(m):
            direction = np.full(m, 1.0e-6, dtype=float)
            direction[k] = 1.0
            asf = np.max(shifted / direction, axis=1)
            idx = int(np.argmin(asf))
            extremes[k] = archive[idx]
            scales[k] = shifted[idx, k]

        # Degenerate/intermediate populations can make an ASF scale zero.
        # The component-wise observed range is the paper-compatible fallback.
        observed_range = np.max(shifted, axis=0)
        scales = np.where(scales > self.eps, scales, observed_range)
        scales = np.maximum(scales, self.eps)

        if self.history_mode == "bounded_archive":
            current = np.unique(F, axis=0)
            current_nd = NonDominatedSorting().do(
                current, only_non_dominated_front=True
            )
            current = current[np.asarray(current_nd, dtype=int)]
            current_shifted = np.maximum(current - ideal, 0.0)
            current_scales = np.empty(m, dtype=float)
            for k in range(m):
                direction = np.full(m, 1.0e-6, dtype=float)
                direction[k] = 1.0
                idx = int(np.argmin(np.max(current_shifted / direction, axis=1)))
                current_scales[k] = current_shifted[idx, k]
            current_range = np.max(current_shifted, axis=0)
            current_scales = np.where(
                current_scales > self.eps, current_scales, current_range
            )
            current_scales = np.maximum(current_scales, self.eps)
            limit = self.scale_ratio_limit
            scales = np.clip(scales, current_scales / limit, current_scales * limit)

        revision = 1 if self._state is None else self._state.revision + 1
        self._state = HyperplaneState(ideal, scales, extremes, revision)
        return self._state

    def project(self, F: np.ndarray, *, update: bool = False) -> np.ndarray:
        F = self._validate_objectives(F)
        if update or self._state is None:
            self.observe(F)
        state = self.state
        normalised = np.maximum(F - state.ideal, 0.0) / state.extreme_scale
        sums = np.sum(normalised, axis=1, keepdims=True)
        uniform = np.full_like(normalised, 1.0 / normalised.shape[1])
        return np.divide(normalised, sums, out=uniform, where=sums > self.eps)

    def extreme_indices(self, F: np.ndarray) -> np.ndarray:
        """Return current-population ASF extremes, one index per objective."""
        F = self._validate_objectives(F)
        if self._state is None:
            self.observe(F)
        shifted = np.maximum(F - self.state.ideal, 0.0)
        indices = []
        for k in range(F.shape[1]):
            direction = np.full(F.shape[1], 1.0e-6, dtype=float)
            direction[k] = 1.0
            indices.append(int(np.argmin(np.max(shifted / direction, axis=1))))
        return np.unique(np.asarray(indices, dtype=int))


class GaussianPreference:
    """Maximum of Gaussian preference grades on the projected hyperplane."""

    def __init__(
        self,
        centers: Iterable[Iterable[float]],
        spreads: Iterable[Iterable[float]],
        *,
        normalizer: Optional[DynamicHyperplane] = None,
        freeze_after_first: bool = False,
        normalization_history: str = "archive",
        normalization_scale_ratio_limit: float = 2.0,
    ) -> None:
        self.centers = _as_2d(centers, "centers")
        self.spreads = _as_2d(spreads, "spreads")
        if self.centers.shape != self.spreads.shape:
            raise ValueError("centers and spreads must have the same shape")
        if np.any(self.centers < 0.0):
            raise ValueError("preference centers must be non-negative")
        if not np.allclose(np.sum(self.centers, axis=1), 1.0, atol=1.0e-8):
            raise ValueError("each preference center must sum to one")
        if np.any(self.spreads <= 0.0):
            raise ValueError("all preference spreads must be positive")
        self.normalizer = normalizer or DynamicHyperplane(
            n_obj=self.centers.shape[1],
            freeze_after_first=freeze_after_first,
            history_mode=normalization_history,
            scale_ratio_limit=normalization_scale_ratio_limit,
        )

    def update(self, centers, spreads) -> None:
        replacement = GaussianPreference(centers, spreads, normalizer=self.normalizer)
        self.centers = replacement.centers
        self.spreads = replacement.spreads

    def preference(self, F: np.ndarray, *, update: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        V = self.normalizer.project(F, update=update)
        diff = (V[:, None, :] - self.centers[None, :, :]) / self.spreads[None, :, :]
        grades = np.exp(-np.sum(diff * diff, axis=2))
        return np.max(grades, axis=1), V

    # Kept only as an explicit guard for old experiment code.  Evaluation
    # fronts must never set the optimizer's normalization state.
    def set_reference_by_F(self, _F_reference: np.ndarray) -> None:
        raise RuntimeError(
            "evaluation/ROI reference sets are forbidden in the core selector; "
            "the optimizer learns normalization from its own population"
        )
