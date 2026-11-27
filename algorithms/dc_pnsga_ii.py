"""Core implementation of DC-PNSGA-II and controlled dual-channel variants.

``build_dc_pnsga2_fixed`` constructs the fixed-capacity DC-PNSGA-II algorithm
presented in the paper: sequential global-first and regional-remainder survival
selection, online robust normalization, dimension-adaptive regional truncation
(2D exclusive HV for m = 2; precomputed target prefixes with full-front ASF
assignment for m >= 3), and fixed dual-criterion tournament mating over the
merged parent pool, with external archive memory and capacity borrowing disabled.
Auxiliary state classes in this module are retained only for exploratory ablations.
Neither an evaluation Pareto front nor an ROI reference set is accepted here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.population import Population
from pymoo.core.selection import Selection
from pymoo.core.survival import Survival
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.survival.rank_and_crowding.metrics import calc_crowding_distance
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from ._shared import AlgorithmBundle
from .normalization import DynamicHyperplane, GaussianPreference, HyperplaneState
from .truncation import preference_target_prefix, truncate_rectangles, weighted_asf_assign


def _pairwise_distances(values: np.ndarray) -> np.ndarray:
    delta = values[:, None, :] - values[None, :, :]
    distances = np.sqrt(np.sum(delta * delta, axis=2))
    np.fill_diagonal(distances, np.inf)
    return distances


def _nearest_distance(values: np.ndarray) -> np.ndarray:
    if len(values) <= 1:
        return np.full(len(values), np.inf)
    return np.min(_pairwise_distances(values), axis=1)


def _unit_rank(values: np.ndarray) -> np.ndarray:
    """Map a larger-is-better signal to deterministic ranks in [0, 1]."""

    values = np.asarray(values, dtype=float)
    if len(values) <= 1:
        return np.ones(len(values), dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(len(values), dtype=float)
    return ranks / float(len(values) - 1)


def _robust_span(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if len(values) <= 1:
        return 0.0
    q25, q75 = np.quantile(values, [0.25, 0.75])
    span = float(q75 - q25)
    if span <= 1.0e-12:
        span = float(np.max(values) - np.min(values))
    return max(span, 0.0)


def balanced_alpha(preference: np.ndarray, diversity: np.ndarray) -> float:
    """Equalise the robust variation contributed by the two ROI signals."""
    preference_span = _robust_span(preference)
    diversity_span = _robust_span(diversity)
    tolerance = 1.0e-12

    # The span-balancing expression below is meaningful only when both
    # signals vary.  At a one-sided degeneracy it would otherwise assign all
    # weight to the constant signal and discard the informative one.
    if preference_span <= tolerance and diversity_span > tolerance:
        return 0.0
    if diversity_span <= tolerance and preference_span > tolerance:
        return 1.0
    total = preference_span + diversity_span
    if total <= tolerance:
        return 0.5
    return float(np.clip(diversity_span / total, 0.0, 1.0))


def roi_convergence_quality(
    F: np.ndarray,
    preference_model: GaussianPreference,
) -> np.ndarray:
    """Parameter-free empirical achievement quality in the current population."""
    state = preference_model.normalizer.state
    normalized = np.maximum(np.asarray(F, dtype=float) - state.ideal, 0.0)
    normalized /= np.maximum(state.extreme_scale, 1.0e-12)
    weights = np.maximum(preference_model.centers, 1.0e-8)
    achievement = np.min(
        np.max(normalized[:, None, :] / weights[None, :, :], axis=2), axis=1
    )
    if len(achievement) <= 1:
        return np.ones(len(achievement), dtype=float)
    order = np.argsort(achievement, kind="mergesort")
    ranks = np.empty(len(achievement), dtype=float)
    ranks[order] = np.arange(len(achievement), dtype=float)
    return 1.0 - ranks / float(len(achievement) - 1)


class RobustCurrentHyperplane(DynamicHyperplane):
    """Paper ASF scales with an optimizer-only Tukey outlier cap."""

    def __init__(self, n_obj: int) -> None:
        super().__init__(n_obj=n_obj, freeze_after_first=False, history_mode="current")
        self.scale_confidence = 0.0

    def observe(self, F: np.ndarray) -> HyperplaneState:
        F = self._validate_objectives(F)
        current_ideal = np.min(F, axis=0)
        ideal = (
            current_ideal
            if self._state is None
            else np.minimum(self._state.ideal, current_ideal)
        )
        shifted = np.maximum(F - ideal, 0.0)
        n_obj = shifted.shape[1]
        extremes = np.empty((n_obj, n_obj), dtype=float)
        scales = np.empty(n_obj, dtype=float)
        for objective in range(n_obj):
            direction = np.full(n_obj, 1.0e-6, dtype=float)
            direction[objective] = 1.0
            index = int(np.argmin(np.max(shifted / direction, axis=1)))
            extremes[objective] = F[index]
            scales[objective] = shifted[index, objective]
        observed_range = np.max(shifted, axis=0)
        scales = np.where(scales > self.eps, scales, observed_range)
        raw_scales = np.maximum(scales.copy(), self.eps)
        q25, q75 = np.quantile(shifted, [0.25, 0.75], axis=0)
        tukey_cap = q75 + 1.5 * (q75 - q25)
        tukey_cap = np.where(tukey_cap > self.eps, tukey_cap, observed_range)
        scales = np.minimum(scales, tukey_cap)
        scales = np.maximum(scales, self.eps)
        self.scale_confidence = float(
            np.min(np.clip(scales / raw_scales, 0.0, 1.0))
        )
        revision = 1 if self._state is None else self._state.revision + 1
        self._archive = F.copy()
        self._state = HyperplaneState(ideal, scales, extremes, revision)
        return self._state


def _choice_without_replacement(rng, n: int, size: int) -> np.ndarray:
    return np.asarray(rng.choice(n, size=size, replace=False), dtype=int)


def _simplex_grid(n_obj: int, partitions: int) -> np.ndarray:
    if n_obj == 2:
        first = np.arange(partitions + 1, dtype=float) / partitions
        return np.column_stack((first, 1.0 - first))
    if n_obj == 3:
        values = []
        for first in range(partitions + 1):
            for second in range(partitions - first + 1):
                third = partitions - first - second
                values.append((first, second, third))
        return np.asarray(values, dtype=float) / partitions
    raise ValueError("dual-channel target construction currently supports two or three objectives")


def _ellipsoid_dirichlet_candidates(
    center: np.ndarray,
    spread: np.ndarray,
    required: int,
    *,
    seed: int = 0,
    batch: int = 4096,
    max_batches: int = 64,
) -> np.ndarray:
    """Rejection-sample simplex points inside the stated preference ellipsoid.

    A Das-Dennis style grid cannot represent points near the simplex centre
    beyond three objectives unless the partition count is a multiple tied to
    the objective count, so the admissible grid set is empty at the partition
    sizes that stay computationally sensible.  Uniform Dirichlet(1, ..., 1)
    draws have no such quantisation, and the acceptance rate stays above
    eight percent for every objective count used here.
    """

    n_obj = len(center)
    rng = np.random.default_rng(int(seed))
    kept: List[np.ndarray] = []
    total = 0
    for _ in range(max_batches):
        draw = rng.dirichlet(np.ones(n_obj), size=int(batch))
        radius2 = np.sum(((draw - center) / spread) ** 2, axis=1)
        inside = draw[radius2 <= 1.0]
        if len(inside):
            kept.append(inside)
            total += len(inside)
        if total >= required:
            break
    if not kept:
        # Degenerate preference: no admissible direction was sampled.
        return center.reshape(1, -1).copy()
    return np.vstack(kept)


def preferred_reference_targets(
    centers: np.ndarray,
    spreads: np.ndarray,
    n_targets: int,
    *,
    oversample: int = 1,
    seed: int = 0,
) -> np.ndarray:
    """Create an evenly spread target set inside the stated preference ellipsoid.

    ``oversample`` requires the simplex grid to supply that multiple of
    ``n_targets`` admissible points before the search stops.  With the default
    of one the routine returns the grid points of the coarsest sufficient
    partition, so target placement is quantised by that partition.  A larger
    factor keeps refining and then lets the max-min pass choose the positions,
    which decouples target placement from the grid resolution.  This matters
    most in two objectives, where the admissible set is a short segment and
    the coarsest sufficient partition is therefore also the final one.
    """
    center = np.asarray(centers, dtype=float)[0]
    spread = np.asarray(spreads, dtype=float)[0]
    n_obj = len(center)
    required = int(n_targets) * max(int(oversample), 1)
    if n_obj > 3:
        # The regular grid degenerates here; fall back to rejection sampling.
        candidates = _ellipsoid_dirichlet_candidates(
            center,
            spread,
            max(required, int(n_targets) * 20),
            seed=seed,
        )
    else:
        candidates = np.empty((0, n_obj), dtype=float)
        for partitions in range(2, 501):
            grid = _simplex_grid(n_obj, partitions)
            radius2 = np.sum(((grid - center) / spread) ** 2, axis=1)
            admissible = grid[radius2 <= 1.0 + 1.0e-12]
            if len(admissible) >= len(candidates):
                candidates = admissible
            if len(candidates) >= required:
                break
    if len(candidates) == 0:
        return np.repeat(center[None, :], n_targets, axis=0)
    if len(candidates) <= n_targets:
        return candidates

    standardized = (candidates - center) / spread
    first = int(np.argmin(np.sum(standardized * standardized, axis=1)))
    selected = [first]
    distance_to_selected = np.linalg.norm(
        standardized - standardized[first], axis=1
    )
    while len(selected) < n_targets:
        distance_to_selected[np.asarray(selected, dtype=int)] = -np.inf
        chosen = int(np.argmax(distance_to_selected))
        selected.append(chosen)
        distance_to_selected = np.minimum(
            distance_to_selected,
            np.linalg.norm(standardized - standardized[chosen], axis=1),
        )
    return candidates[np.asarray(selected, dtype=int)]


def _weighted_asf_assign(
    normalized: np.ndarray,
    targets: np.ndarray,
    need: int,
) -> np.ndarray:
    """Assign one candidate per preference target by minimum weighted ASF.

    This is the selection rule already used for archive output, exposed so it
    can also act directly on the current ROI candidate set.
    """

    available = np.ones(len(normalized), dtype=bool)
    selected: List[int] = []
    for target in targets:
        if len(selected) >= need:
            break
        pool = np.flatnonzero(available)
        if len(pool) == 0:
            break
        weights = np.maximum(target, 1.0e-8)
        scalar = np.max(normalized[pool] / weights, axis=1)
        chosen = int(pool[int(np.argmin(scalar))])
        selected.append(chosen)
        available[chosen] = False
    if len(selected) < need:
        pool = np.flatnonzero(available)
        if len(pool) > 0:
            order = np.argsort(np.sum(normalized[pool], axis=1), kind="mergesort")
            selected.extend(pool[order[: need - len(selected)]].tolist())
    return np.asarray(selected[:need], dtype=int)


@dataclass
class DualChannelState:
    alpha: float = 0.0
    tau: float = 0.0
    alpha_history: List[float] = field(default_factory=list)
    tau_history: List[float] = field(default_factory=list)
    stability_history: List[float] = field(default_factory=list)
    maturity_history: List[float] = field(default_factory=list)
    mean_preference_history: List[float] = field(default_factory=list)
    scale_confidence_history: List[float] = field(default_factory=list)
    # The scale-confidence factor kappa fires when the Tukey cap clips an ASF
    # extreme.  Measurement showed that on ZDT1, ZDT3 and DTLZ1 the clip is
    # driven by the dual channel's own ROI cluster compressing the IQR rather
    # than by outliers, which duplicates what (1 - mean_G) already does
    # explicitly.  Set this false for the specified tau = S * M * (1 - mean_G).
    use_scale_confidence: bool = True
    global_count_history: List[int] = field(default_factory=list)
    roi_count_history: List[int] = field(default_factory=list)
    _last_revision: int = 0
    _previous_ideal: Optional[np.ndarray] = None
    _previous_scale: Optional[np.ndarray] = None

    def update_tau(
        self,
        preference_model: GaussianPreference,
        rank: np.ndarray,
        grades: np.ndarray,
    ) -> float:
        normalizer_state = preference_model.normalizer.state
        if normalizer_state.revision == self._last_revision:
            stability = self.stability_history[-1] if self.stability_history else 0.0
        elif self._previous_ideal is None or self._previous_scale is None:
            stability = 0.0
        else:
            scale_denominator = (
                np.abs(normalizer_state.extreme_scale)
                + np.abs(self._previous_scale)
                + 1.0e-12
            )
            scale_drift = float(
                np.mean(
                    2.0
                    * np.abs(normalizer_state.extreme_scale - self._previous_scale)
                    / scale_denominator
                )
            )
            ideal_denominator = 0.5 * (
                np.abs(normalizer_state.extreme_scale)
                + np.abs(self._previous_scale)
            ) + 1.0e-12
            ideal_drift = float(
                np.mean(
                    np.abs(normalizer_state.ideal - self._previous_ideal)
                    / ideal_denominator
                )
            )
            stability = 1.0 / (1.0 + scale_drift + ideal_drift)

        first_rank = int(np.min(rank))
        maturity = float(np.mean(rank == first_rank))
        mean_preference = float(np.mean(grades))
        scale_confidence = float(
            getattr(preference_model.normalizer, "scale_confidence", 1.0)
        )
        gate_confidence = scale_confidence if self.use_scale_confidence else 1.0
        self.tau = float(
            np.clip(
                stability
                * gate_confidence
                * maturity
                * (1.0 - mean_preference),
                0.0,
                1.0,
            )
        )
        self._last_revision = int(normalizer_state.revision)
        self._previous_ideal = normalizer_state.ideal.copy()
        self._previous_scale = normalizer_state.extreme_scale.copy()
        self.tau_history.append(self.tau)
        self.stability_history.append(float(stability))
        self.maturity_history.append(maturity)
        self.mean_preference_history.append(mean_preference)
        self.scale_confidence_history.append(scale_confidence)
        return self.tau


@dataclass
class MaturityGatedDualChannelState(DualChannelState):
    """Legacy adaptive state, separate from fixed-capacity reproduction.

    Unlike the legacy feedback product, this state does not multiply maturity
    by preference deficit.  A high tau therefore has one unambiguous meaning:
    the optimizer geometry is stable enough to transfer capacity from global
    exploration to the stated preference neighbourhood.
    """

    def update_tau(
        self,
        preference_model: GaussianPreference,
        rank: np.ndarray,
        grades: np.ndarray,
    ) -> float:
        normalizer_state = preference_model.normalizer.state
        if normalizer_state.revision == self._last_revision:
            stability = self.stability_history[-1] if self.stability_history else 0.0
        elif self._previous_ideal is None or self._previous_scale is None:
            stability = 0.0
        else:
            scale_denominator = (
                np.abs(normalizer_state.extreme_scale)
                + np.abs(self._previous_scale)
                + 1.0e-12
            )
            scale_drift = float(
                np.mean(
                    2.0
                    * np.abs(normalizer_state.extreme_scale - self._previous_scale)
                    / scale_denominator
                )
            )
            ideal_denominator = 0.5 * (
                np.abs(normalizer_state.extreme_scale)
                + np.abs(self._previous_scale)
            ) + 1.0e-12
            ideal_drift = float(
                np.mean(
                    np.abs(normalizer_state.ideal - self._previous_ideal)
                    / ideal_denominator
                )
            )
            stability = 1.0 / (1.0 + scale_drift + ideal_drift)

        first_rank = int(np.min(rank))
        maturity = float(np.mean(rank == first_rank))
        mean_preference = float(np.mean(grades))
        scale_confidence = float(
            getattr(preference_model.normalizer, "scale_confidence", 1.0)
        )
        gate_confidence = scale_confidence if self.use_scale_confidence else 1.0
        self.tau = float(
            np.clip(stability * gate_confidence * maturity, 0.0, 1.0)
        )
        self._last_revision = int(normalizer_state.revision)
        self._previous_ideal = normalizer_state.ideal.copy()
        self._previous_scale = normalizer_state.extreme_scale.copy()
        self.tau_history.append(self.tau)
        self.stability_history.append(float(stability))
        self.maturity_history.append(maturity)
        self.mean_preference_history.append(mean_preference)
        self.scale_confidence_history.append(scale_confidence)
        return self.tau


class PNSGA2ADualChannelTournament(Selection):
    """One global parent and one ROI parent, with strict rank protection."""

    def __init__(
        self,
        preference: GaussianPreference,
        state: DualChannelState,
        *,
        pressure: int = 3,
        gated_coordination: bool = False,
        use_state_tau: bool = True,
        mating_mode: str = "fixed",
        roi_score_mode: str = "compound",
        track_fixed_diagnostics: bool = True,
    ) -> None:
        super().__init__()
        if pressure < 2:
            raise ValueError("pressure must be at least two")
        if mating_mode not in ("fixed", "shift", "full"):
            raise ValueError("mating_mode must be fixed, shift or full")
        if roi_score_mode not in ("compound", "tau_blend", "preference"):
            raise ValueError(
                "roi_score_mode must be compound, tau_blend or preference"
            )
        self.roi_score_mode = str(roi_score_mode)
        self.preference_model = preference
        self.state = state
        self.pressure = int(pressure)
        self.gated_coordination = bool(gated_coordination)
        self.use_state_tau = bool(use_state_tau)
        self.mating_mode = str(mating_mode)
        self.track_fixed_diagnostics = track_fixed_diagnostics
        self._role_rng: Optional[np.random.Generator] = None

    def _roi_score(self, F, rank, grades, projected):
        if (not self.track_fixed_diagnostics and self.mating_mode == "fixed"
                and self.roi_score_mode == "preference" and self.use_state_tau
                and not self.gated_coordination):
            return grades
        nearest = _nearest_distance(projected)
        if self.gated_coordination:
            diversity = _unit_rank(nearest)
        else:
            finite = nearest[np.isfinite(nearest)]
            scale = (
                1.0
                if len(finite) == 0
                else float(np.quantile(finite, 0.9)) + 1.0e-12
            )
            diversity = np.clip(nearest / scale, 0.0, 1.0)
            diversity[~np.isfinite(diversity)] = 1.0
        if not self.use_state_tau:
            # Sequential ablation control: keep the two parent roles and use
            # a fixed, symmetric ROI score without state feedback, convergence
            # debt, or a generation schedule.
            tau = 0.5
            self.state.tau = tau
            roi_score = tau * grades + (1.0 - tau) * diversity
        else:
            tau = self.state.update_tau(self.preference_model, rank, grades)
            convergence = roi_convergence_quality(F, self.preference_model)
            if self.gated_coordination:
                alpha = balanced_alpha(grades, diversity)
                local_roi_score = alpha * grades + (1.0 - alpha) * diversity
                roi_score = (1.0 - tau) * convergence + tau * local_roi_score
            elif self.roi_score_mode == "preference":
                # Attribution arm: the ROI role uses the stated preference only.
                roi_score = grades
            elif self.roi_score_mode == "tau_blend":
                # Attribution arm: drop the cumulative-maturity convergence layer.
                roi_score = tau * grades + (1.0 - tau) * diversity
            else:
                cumulative_maturity = float(np.mean(self.state.maturity_history))
                mature_roi_score = tau * grades + (1.0 - tau) * diversity
                # A slowly maturing first front leaves a persistent convergence debt.
                # Requiring the debt signal twice damps incidental early transients
                # without a threshold or a problem-name branch.
                convergence_debt = (1.0 - cumulative_maturity) ** 2
                roi_score = (
                    (1.0 - convergence_debt) * mature_roi_score
                    + convergence_debt * convergence
                )
        return roi_score

    def _do(self, problem, pop, n_select, n_parents=2, **kwargs):
        F = np.asarray(pop.get("F"), dtype=float)
        rank = np.asarray(pop.get("rank"), dtype=int)
        crowding = np.asarray(pop.get("crowding"), dtype=float)
        grades, projected = self.preference_model.preference(F, update=False)
        roi_score = self._roi_score(F, rank, grades, projected)
        pop.set("pref", grades)
        pop.set("v", projected)
        rng = kwargs.get("random_state", np.random.default_rng())
        parents = np.empty((n_select, n_parents), dtype=int)

        def global_better(a: int, b: int) -> int:
            if rank[a] != rank[b]:
                return a if rank[a] < rank[b] else b
            if crowding[a] != crowding[b]:
                return a if crowding[a] > crowding[b] else b
            return min(a, b)

        def roi_better(a: int, b: int) -> int:
            if rank[a] != rank[b]:
                return a if rank[a] < rank[b] else b
            if roi_score[a] != roi_score[b]:
                return a if roi_score[a] > roi_score[b] else b
            return min(a, b)

        # "fixed" consumes no extra draw, so it stays bit-identical to the
        # published configuration.  The adaptive modes use a dedicated stream.
        roi_role = np.zeros((n_select, n_parents), dtype=bool)
        roi_role[:, 1::2] = True
        if self.mating_mode != "fixed":
            if self._role_rng is None:
                self._role_rng = np.random.default_rng(int(rng.integers(0, 2**62)))
            tau_now = float(np.clip(self.state.tau, 0.0, 1.0))
            draw = self._role_rng.random((n_select, n_parents))
            if self.mating_mode == "shift":
                roi_role[:, 0::2] = draw[:, 0::2] < tau_now
            else:
                roi_role = draw < tau_now

        for mating in range(n_select):
            for parent_role in range(n_parents):
                candidates = _choice_without_replacement(
                    rng, len(pop), min(self.pressure, len(pop))
                )
                winner = int(candidates[0])
                comparator = (
                    roi_better if roi_role[mating, parent_role] else global_better
                )
                for candidate in candidates[1:]:
                    winner = comparator(int(candidate), winner)
                parents[mating, parent_role] = winner
        return parents


class PNSGA2ADualChannelSurvival(Survival):
    """Protected global/ROI quotas with debt-triggered convergence borrowing."""

    def __init__(
        self,
        preference: GaussianPreference,
        state: DualChannelState,
        *,
        adaptive_preference_gate: bool = False,
        adaptive_capacity: bool = False,
        active_archive_memory: bool = False,
        protect_archive_channel: bool = False,
        use_adaptive_alpha: bool = True,
        use_capacity_borrowing: bool = True,
        global_ratio: float = 0.5,
        roi_selector: str = "greedy",
        archive_ratio: float = 1.0,
        target_oversample: int = 1,
        m2_exact_hv: bool = False,
        m2_radius_mode: str = "unit",
        hv_mc_samples: int = 2048,
        hv_mc_rounds: int = 4,
        hv_mc_seed: int = 0,
        prefix_capacity: int | None = None,
        record_inactive_archive: bool = True,
        track_alpha_diagnostics: bool = True,
    ) -> None:
        # Engineering applications can add surrogate-validity and physical
        # inequality constraints.  Let pymoo rank feasible solutions first and
        # use the dual-channel policy only inside the feasible subset.  The
        # unconstrained benchmark behaviour is unchanged.
        super().__init__(filter_infeasible=True)
        self.preference_model = preference
        self.state = state
        self.adaptive_preference_gate = bool(adaptive_preference_gate)
        self.adaptive_capacity = bool(adaptive_capacity)
        self.active_archive_memory = bool(active_archive_memory)
        self.protect_archive_channel = bool(protect_archive_channel)
        self.use_adaptive_alpha = bool(use_adaptive_alpha)
        self.use_capacity_borrowing = bool(use_capacity_borrowing)
        # Share of survival slots held by the global channel.  The ROI channel
        # receives the remainder, so this single number is the trade-off dial
        # between region quality and front retention.
        self.global_ratio = float(np.clip(global_ratio, 0.05, 0.95))
        if roi_selector not in ("greedy", "targets", "hv", "niche"):
            raise ValueError(
                "roi_selector must be greedy, targets, hv or niche"
            )
        self.roi_selector = str(roi_selector)
        self.archive_ratio = float(np.clip(archive_ratio, 0.0, 1.0))
        self.target_oversample = max(int(target_oversample), 1)
        if m2_radius_mode not in ("unit", "maturity"):
            raise ValueError("m2_radius_mode must be unit or maturity")
        self.m2_exact_hv = bool(m2_exact_hv)
        self.m2_radius_mode = str(m2_radius_mode)
        self.hv_mc_samples = max(int(hv_mc_samples), 16)
        self.hv_mc_rounds = max(int(hv_mc_rounds), 1)
        self._hv_rng = np.random.default_rng(int(hv_mc_seed))
        self._target_cache: dict = {}
        self.prefix_capacity = prefix_capacity
        self._target_prefix = None
        self._prefix_preference = None
        if prefix_capacity is not None and (preference.centers.shape[1] > 2 or not m2_exact_hv):
            self._prepare_target_prefix()
        self.record_inactive_archive = record_inactive_archive
        self.track_alpha_diagnostics = track_alpha_diagnostics
        self.nds = NonDominatedSorting()
        self.archive_F: Optional[np.ndarray] = None
        self.archive_X: Optional[np.ndarray] = None

    def _update_archive(
        self,
        F: np.ndarray,
        pop_size: int,
        X: Optional[np.ndarray] = None,
    ) -> None:
        merged_F = F if self.archive_F is None else np.vstack((self.archive_F, F))
        if X is not None:
            merged_X = X if self.archive_X is None else np.vstack((self.archive_X, X))
        else:
            merged_X = None
        _, unique_indices = np.unique(merged_F, axis=0, return_index=True)
        unique_indices = np.sort(unique_indices)
        merged_F = merged_F[unique_indices]
        if merged_X is not None:
            merged_X = merged_X[unique_indices]
        nondominated = self.nds.do(merged_F, only_non_dominated_front=True)
        archive_indices = np.asarray(nondominated, dtype=int)
        archive = merged_F[archive_indices]
        archive_X = None if merged_X is None else merged_X[archive_indices]
        capacity = max(int(pop_size) ** 2, int(pop_size))
        if len(archive) > capacity:
            order = np.lexsort(archive.T[::-1])
            positions = np.linspace(0, len(order) - 1, capacity).round().astype(int)
            keep = order[positions]
            archive = archive[keep]
            if archive_X is not None:
                archive_X = archive_X[keep]
        self.archive_F = archive
        self.archive_X = archive_X

    def preferred_archive_output(self, n_output: int) -> np.ndarray:
        if self.archive_F is None or len(self.archive_F) == 0:
            raise RuntimeError("the dual-channel archive is empty")
        archive = np.asarray(self.archive_F, dtype=float)
        if len(archive) <= n_output:
            return archive.copy()
        # A final-generation normalizer is appropriate for mating/survival but
        # can mis-project a cross-generation archive.  Rebuild an optimizer-
        # only archive hyperplane once at termination; evaluation data remains
        # structurally unreachable from this method.
        archive_normalizer = RobustCurrentHyperplane(archive.shape[1])
        archive_normalizer.observe(archive)
        archive_preference = GaussianPreference(
            self.preference_model.centers,
            self.preference_model.spreads,
            normalizer=archive_normalizer,
        )
        if archive.shape[1] == 2:
            cumulative_maturity = (
                float(np.mean(self.state.maturity_history))
                if self.state.maturity_history
                else 1.0
            )
            radius = cumulative_maturity / float(archive.shape[1])
            grades, _ = archive_preference.preference(archive, update=False)
            radius2 = -np.log(np.maximum(grades, np.finfo(float).tiny))
            pool = np.flatnonzero(radius2 <= radius * radius + 1.0e-12)
            if len(pool) < n_output:
                pool = np.argsort(-grades, kind="mergesort")[:n_output]
            ordered = pool[
                np.argsort(archive[pool, 0], kind="mergesort")
            ].tolist()
            # In two objectives, the internal rectangle contribution is
            # reference-point free.  Protect the two ROI boundary endpoints
            # and remove the least-contributing internal point iteratively.
            while len(ordered) > n_output:
                indices = np.asarray(ordered, dtype=int)
                x = archive[indices, 0]
                y = archive[indices, 1]
                contribution = np.full(len(indices), np.inf, dtype=float)
                contribution[1:-1] = (
                    np.maximum(x[2:] - x[1:-1], 0.0)
                    * np.maximum(y[:-2] - y[1:-1], 0.0)
                )
                ordered.pop(int(np.argmin(contribution)))
            return archive[np.asarray(ordered, dtype=int)]
        targets = preferred_reference_targets(
            self.preference_model.centers,
            self.preference_model.spreads,
            n_output,
        )
        normalizer_state = archive_normalizer.state
        normalized = np.maximum(archive - normalizer_state.ideal, 0.0)
        normalized /= np.maximum(normalizer_state.extreme_scale, 1.0e-12)
        available = np.ones(len(archive), dtype=bool)
        selected: List[int] = []
        for target in targets:
            candidate_indices = np.flatnonzero(available)
            if len(candidate_indices) == 0:
                break
            weights = np.maximum(target, 1.0e-8)
            scalar = np.max(normalized[candidate_indices] / weights, axis=1)
            chosen = int(candidate_indices[int(np.argmin(scalar))])
            selected.append(chosen)
            available[chosen] = False
        if len(selected) < min(n_output, len(archive)):
            candidate_indices = np.flatnonzero(available)
            convergence = np.sum(normalized[candidate_indices], axis=1)
            needed = min(n_output, len(archive)) - len(selected)
            selected.extend(
                candidate_indices[np.argsort(convergence, kind="mergesort")[:needed]].tolist()
            )
        return archive[np.asarray(selected, dtype=int)]

    def preferred_archive_population(
        self, n_output: int, *, problem=None
    ) -> Population:
        """Return evaluated archive members for in-search memory injection.

        The survival operator receives only feasible members when
        ``filter_infeasible=True``.  Archived members are therefore feasible,
        but their constraint arrays must still be restored when they are
        merged into a constrained engineering population.  Otherwise pymoo
        sees heterogeneous ``G/H/CV`` shapes at termination.
        """

        if self.archive_X is None:
            raise RuntimeError("the active archive has no aligned decision vectors")
        preferred_F = self.preferred_archive_output(n_output)
        lookup = {row.tobytes(): index for index, row in enumerate(self.archive_F)}
        indices = np.asarray(
            [lookup[np.asarray(row, dtype=float).tobytes()] for row in preferred_F],
            dtype=int,
        )
        count = len(indices)
        n_ieq = int(getattr(problem, "n_ieq_constr", 0)) if problem is not None else 0
        n_eq = int(getattr(problem, "n_eq_constr", 0)) if problem is not None else 0
        return Population.new(
            X=self.archive_X[indices],
            F=self.archive_F[indices],
            G=np.zeros((count, n_ieq), dtype=float),
            H=np.zeros((count, n_eq), dtype=float),
            CV=np.zeros((count, 1), dtype=float),
        )

    @staticmethod
    def _front_geometry(F: np.ndarray, fronts) -> tuple[np.ndarray, np.ndarray]:
        rank = np.full(len(F), np.iinfo(np.int32).max, dtype=int)
        crowding = np.zeros(len(F), dtype=float)
        for front_rank, front in enumerate(fronts):
            front = np.asarray(front, dtype=int)
            rank[front] = front_rank
            crowding[front] = calc_crowding_distance(F[front])
        return rank, crowding

    def _global_quota(self, n_survive: int, n_obj: int) -> int:
        if self.adaptive_capacity:
            tau = float(np.clip(self.state.tau, 0.0, 1.0))
            minimum_global = min(n_survive, n_obj)
            return minimum_global + int(
                np.ceil((1.0 - tau) * (n_survive - minimum_global))
            )
        base_global_quota = max(1, int(round(self.global_ratio * n_survive)))
        if not self.use_capacity_borrowing:
            return base_global_quota
        if self.state.maturity_history:
            maturity_debt = 1.0 - float(self.state.maturity_history[-1])
            convergence_debt = maturity_debt ** 3
        else:
            convergence_debt = 0.0
        return base_global_quota + int(
            np.rint((n_survive - base_global_quota) * convergence_debt)
        )

    def _prepare_target_prefix(self):
        center, spread = self.preference_model.centers[0], self.preference_model.spreads[0]
        self._target_prefix = preference_target_prefix(center, spread, self.prefix_capacity)
        self._prefix_preference = center.copy(), spread.copy()

    def _roi_targets(self, need: int) -> np.ndarray:
        """Cache the evenly spread target set inside the stated ROI ellipsoid."""

        if self.prefix_capacity is not None:
            if need > self.prefix_capacity:
                raise ValueError("Requested target count exceeds the precomputed ROI capacity.")
            if (self._prefix_preference is None
                    or not np.array_equal(self._prefix_preference[0], self.preference_model.centers[0])
                    or not np.array_equal(self._prefix_preference[1], self.preference_model.spreads[0])):
                self._prepare_target_prefix()
            return self._target_prefix[:need]

        cached = self._target_cache.get(int(need))
        if cached is None:
            cached = preferred_reference_targets(
                self.preference_model.centers,
                self.preference_model.spreads,
                int(need),
                oversample=self.target_oversample,
            )
            self._target_cache[int(need)] = cached
        return cached

    def _truncate_roi_hv2(
        self,
        F: np.ndarray,
        need: int,
    ) -> tuple[np.ndarray, List[float]]:
        """Exact two-objective hypervolume-contribution truncation in the ROI.

        With two objectives the contribution of an interior point to the
        dominated region is the rectangle its removal exposes, so the exact
        least-contributing point can be found without a reference point and
        without the target set that ``m >= 3`` requires.  A Gaussian radius
        gate restricts the candidate pool first, otherwise the criterion would
        spread survivors along the whole front instead of the stated ROI.
        """

        grades, _ = self.preference_model.preference(F, update=False)
        if self.m2_radius_mode == "maturity" and self.state.maturity_history:
            radius = float(np.mean(self.state.maturity_history)) / float(F.shape[1])
        else:
            radius = 1.0
        # G = exp(-r^2) on the projected simplex, so r^2 = -log G.
        radius2 = -np.log(np.maximum(grades, np.finfo(float).tiny))
        pool = np.flatnonzero(radius2 <= radius * radius + 1.0e-12)
        if len(pool) < need:
            pool = np.argsort(-grades, kind="mergesort")[:need]
        ordered = pool[np.argsort(F[pool, 0], kind="mergesort")]
        if self.prefix_capacity is not None:
            return truncate_rectangles(F, ordered, need), []
        ordered = ordered.tolist()
        while len(ordered) > need:
            indices = np.asarray(ordered, dtype=int)
            x = F[indices, 0]
            y = F[indices, 1]
            # The two ROI endpoints are protected by an infinite contribution.
            contribution = np.full(len(indices), np.inf, dtype=float)
            contribution[1:-1] = (
                np.maximum(x[2:] - x[1:-1], 0.0)
                * np.maximum(y[:-2] - y[1:-1], 0.0)
            )
            ordered.pop(int(np.argmin(contribution)))
        return np.asarray(ordered, dtype=int), []

    def _roi_gate(self, F: np.ndarray, need: int) -> np.ndarray:
        """Restrict candidates to the stated one-sigma preference ellipsoid.

        Without the gate a hypervolume criterion spreads survivors along the
        whole front instead of the region the decision maker asked for.
        """

        grades, _ = self.preference_model.preference(F, update=False)
        radius2 = -np.log(np.maximum(grades, np.finfo(float).tiny))
        pool = np.flatnonzero(radius2 <= 1.0 + 1.0e-12)
        if len(pool) < need:
            pool = np.argsort(-grades, kind="mergesort")[:need]
        return pool

    def _truncate_roi_hv_mc(
        self,
        F: np.ndarray,
        need: int,
    ) -> tuple[np.ndarray, List[float]]:
        """HypE-style Monte Carlo hypervolume-contribution truncation.

        Exact contributions are only affordable in two objectives, so for
        m >= 3 the exclusive contribution is estimated by sampling a box that
        bounds the gated candidates.  Removal proceeds in a few rounds rather
        than one at a time: one-shot assignment is the cheapest but ignores
        how removals interact, while removing singly costs a pass per victim.
        """

        pool = self._roi_gate(F, need)
        if len(pool) <= need:
            return pool[:need], []

        points = np.asarray(F, dtype=float)[pool]
        lower = points.min(axis=0)
        span = np.maximum(points.max(axis=0) - lower, 1.0e-12)
        unit = (points - lower) / span
        samples = self._hv_rng.random((self.hv_mc_samples, points.shape[1])) * 1.1
        # dominates[s, i] is true when candidate i weakly dominates sample s.
        dominates = np.all(unit[None, :, :] <= samples[:, None, :], axis=2)

        alive = np.ones(len(pool), dtype=bool)
        for round_index in range(self.hv_mc_rounds):
            remaining_rounds = self.hv_mc_rounds - round_index
            drop = int(np.ceil((int(alive.sum()) - need) / remaining_rounds))
            if drop <= 0:
                break
            # HypE shares each dominated sample by 1/k over its k dominators
            # instead of crediting only exclusively dominated samples.  With a
            # dense ROI the exclusive regions are far smaller than the sampling
            # resolution, so the exclusive estimate collapses to noise while
            # the shared estimate stays informative and matches the batch
            # removal actually performed below.
            live_dominates = dominates & alive[None, :]
            dominator_count = live_dominates.sum(axis=1)
            share = np.where(
                dominator_count > 0, 1.0 / np.maximum(dominator_count, 1), 0.0
            )
            contribution = (live_dominates * share[:, None]).sum(axis=0)
            contribution[~alive] = np.inf
            victims = np.argsort(contribution, kind="mergesort")[:drop]
            alive[victims] = False
        if int(alive.sum()) > need:
            # Rounding can leave a small surplus; drop the least preferred.
            grades, _ = self.preference_model.preference(F[pool], update=False)
            order = np.argsort(np.where(alive, grades, np.inf), kind="mergesort")
            alive[order[: int(alive.sum()) - need]] = False
        return pool[np.flatnonzero(alive)][:need], []

    def _truncate_roi_niche(
        self,
        F: np.ndarray,
        need: int,
    ) -> tuple[np.ndarray, List[float]]:
        """NSGA-III niching restricted to the stated preference region.

        Same localised directions as the target-assignment branch, but
        survivors are chosen by Deb and Jain's association-plus-niche-count
        rule rather than one-per-target achievement matching: each candidate is
        associated with the direction of smallest perpendicular distance, and
        the least crowded direction repeatedly claims a member.

        Two deliberate deviations from the published rule, both for
        reproducibility: ties among equally crowded directions are broken with
        the operator's own seeded generator, and a direction that already holds
        a member takes its first remaining associate instead of a random one.
        Niche counts start at zero because the operator receives one truncated
        front at a time, which matches the information the target-assignment
        branch is given.
        """

        pool = self._roi_gate(F, need)
        if len(pool) <= need:
            return pool[:need], []

        state = self.preference_model.normalizer.state
        normalized = np.maximum(np.asarray(F, dtype=float)[pool] - state.ideal, 0.0)
        normalized /= np.maximum(state.extreme_scale, 1.0e-12)

        directions = self._roi_targets(need)
        unit = directions / np.maximum(
            np.linalg.norm(directions, axis=1, keepdims=True), 1.0e-12
        )
        projection = normalized @ unit.T
        squared = np.sum(normalized * normalized, axis=1, keepdims=True)
        perpendicular = np.sqrt(np.maximum(squared - projection * projection, 0.0))

        association = np.argmin(perpendicular, axis=1)
        distance = perpendicular[np.arange(len(pool)), association]

        niche = np.zeros(len(unit), dtype=int)
        exhausted = np.zeros(len(unit), dtype=bool)
        available = np.ones(len(pool), dtype=bool)
        selected: List[int] = []
        while len(selected) < need:
            live = np.flatnonzero(~exhausted)
            if len(live) == 0:
                break
            tied = live[niche[live] == niche[live].min()]
            chosen_direction = int(
                tied[0] if len(tied) == 1
                else tied[self._hv_rng.integers(len(tied))]
            )
            members = np.flatnonzero(available & (association == chosen_direction))
            if len(members) == 0:
                exhausted[chosen_direction] = True
                continue
            if niche[chosen_direction] == 0:
                pick = int(members[int(np.argmin(distance[members]))])
            else:
                pick = int(members[0])
            selected.append(pick)
            available[pick] = False
            niche[chosen_direction] += 1
        if len(selected) < need:
            rest = np.flatnonzero(available)
            order = np.argsort(distance[rest], kind="mergesort")
            selected.extend(rest[order[: need - len(selected)]].tolist())
        return pool[np.asarray(selected[:need], dtype=int)], []

    def _truncate_roi_targets(
        self,
        F: np.ndarray,
        need: int,
    ) -> tuple[np.ndarray, List[float]]:
        """Target-assignment ROI truncation; alpha plays no role here."""

        state = self.preference_model.normalizer.state
        normalized = np.maximum(np.asarray(F, dtype=float) - state.ideal, 0.0)
        normalized /= np.maximum(state.extreme_scale, 1.0e-12)
        assign = weighted_asf_assign if self.prefix_capacity is not None else _weighted_asf_assign
        chosen = assign(normalized, self._roi_targets(need), int(need))
        return chosen, []

    def _truncate_roi(
        self,
        F: np.ndarray,
        need: int,
        *,
        tau: float = 0.0,
    ) -> tuple[np.ndarray, List[float]]:
        if need <= 0:
            return np.empty(0, dtype=int), []
        if len(F) <= need:
            return np.arange(len(F), dtype=int), []
        if self.roi_selector == "hv":
            # Exact where the contribution is analytic, Monte Carlo otherwise.
            if F.shape[1] == 2:
                return self._truncate_roi_hv2(F, need)
            return self._truncate_roi_hv_mc(F, need)
        if self.roi_selector in ("targets", "niche"):
            if self.m2_exact_hv and F.shape[1] == 2:
                return self._truncate_roi_hv2(F, need)
            if self.roi_selector == "niche":
                return self._truncate_roi_niche(F, need)
            return self._truncate_roi_targets(F, need)

        grades, projected = self.preference_model.preference(F, update=False)
        candidate_indices = np.arange(len(F), dtype=int)
        if self.adaptive_preference_gate:
            tau = float(np.clip(tau, 0.0, 1.0))
            gate_count = need + int(np.ceil((1.0 - tau) * (len(F) - need)))
            grade_order = np.argsort(-grades, kind="mergesort")
            candidate_indices = grade_order[:gate_count]
            if gate_count <= need:
                return candidate_indices[:need], [1.0]
            grades = grades[candidate_indices]
            projected = projected[candidate_indices]

        distances = _pairwise_distances(projected)
        nearest = np.min(distances, axis=1)
        if self.adaptive_preference_gate:
            diversity = _unit_rank(nearest)
        else:
            scale = float(np.quantile(nearest, 0.9)) + 1.0e-12
            diversity = np.clip(nearest / scale, 0.0, 1.0)
        alphas: List[float] = []
        alpha = (
            balanced_alpha(grades, diversity)
            if self.use_adaptive_alpha
            else 0.5
        )
        alphas.append(alpha)
        base = alpha * grades + (1.0 - alpha) * diversity
        first = int(
            np.argmax(
                base
                + 1.0e-9 * grades
                - 1.0e-15 * np.arange(len(grades))
            )
        )
        selected = [first]
        remaining = [index for index in range(len(grades)) if index != first]

        while len(selected) < need:
            rem = np.asarray(remaining, dtype=int)
            distance_to_selected = np.min(
                distances[np.ix_(rem, np.asarray(selected, dtype=int))], axis=1
            )
            if self.adaptive_preference_gate:
                diversity = _unit_rank(distance_to_selected)
            else:
                scale = float(np.quantile(distance_to_selected, 0.9)) + 1.0e-12
                diversity = np.clip(distance_to_selected / scale, 0.0, 1.0)
            alpha = (
                balanced_alpha(grades[rem], diversity)
                if self.use_adaptive_alpha
                else 0.5
            )
            alphas.append(alpha)
            score = alpha * grades[rem] + (1.0 - alpha) * diversity
            position = int(
                np.argmax(score + 1.0e-9 * grades[rem] - 1.0e-15 * rem)
            )
            chosen = int(rem[position])
            selected.append(chosen)
            remaining.remove(chosen)
        selected = np.asarray(selected, dtype=int)
        return candidate_indices[selected], alphas

    def _select_global(self, F, fronts, n_survive, memory_count):
        rank, crowding = self._front_geometry(F, fronts)
        global_quota = self._global_quota(n_survive, F.shape[1])
        order = np.lexsort((np.arange(len(F)), -crowding, rank))
        memory_indices: List[int] = []
        if self.protect_archive_channel and memory_count > 0:
            memory_indices = list(range(len(F) - memory_count, len(F)))
            memory_keys = {F[index].tobytes() for index in memory_indices}
            global_indices = []
            for index in order.tolist():
                index = int(index)
                if F[index].tobytes() in memory_keys:
                    continue
                global_indices.append(index)
                if len(global_indices) >= global_quota:
                    break
        elif self.adaptive_capacity:
            protected = self.preference_model.normalizer.extreme_indices(F).tolist()
            global_indices = []
            for index in protected + order.tolist():
                index = int(index)
                if index not in global_indices:
                    global_indices.append(index)
                if len(global_indices) >= global_quota:
                    break
        else:
            global_indices = order[:global_quota].tolist()
        return global_indices, memory_indices, rank, crowding

    def _select_region(self, F, fronts, n_survive, global_indices, memory_indices):
        roi_need = n_survive - len(global_indices)
        roi_indices: List[int] = memory_indices[:roi_need]
        selected = set(global_indices + roi_indices)
        alpha_observations: List[float] = []

        for front in fronts:
            candidates = np.asarray(
                [int(index) for index in front if int(index) not in selected],
                dtype=int,
            )
            if len(candidates) == 0:
                continue
            remaining = roi_need - len(roi_indices)
            if remaining <= 0:
                break
            if len(candidates) <= remaining:
                chosen = candidates
            else:
                local, local_alphas = self._truncate_roi(
                    F[candidates],
                    remaining,
                    tau=self.state.tau if self.adaptive_preference_gate else 0.0,
                )
                chosen = candidates[local]
                alpha_observations.extend(local_alphas)
            roi_indices.extend(chosen.tolist())
            selected.update(chosen.tolist())
        return roi_indices, alpha_observations

    def _do(self, problem, pop, n_survive, **kwargs):
        memory_count = 0
        if (
            self.active_archive_memory
            and self.archive_F is not None
            and self.archive_X is not None
        ):
            if self.protect_archive_channel:
                planned_global = self._global_quota(n_survive, int(problem.n_obj))
                roi_capacity = n_survive - planned_global
                memory_slots = int(np.ceil(self.archive_ratio * roi_capacity))
            else:
                memory_slots = n_survive
            if memory_slots > 0:
                memory = self.preferred_archive_population(
                    memory_slots, problem=problem
                )
                memory_count = len(memory)
                pop = Population.merge(pop, memory)
        F = np.asarray(pop.get("F"), dtype=float)
        if self.active_archive_memory or self.record_inactive_archive:
            X = np.asarray(pop.get("X"), dtype=float)
            self._update_archive(F, n_survive, X=X)
        self.preference_model.normalizer.observe(F)
        fronts = self.nds.do(F)
        global_indices, memory_indices, rank, crowding = self._select_global(
            F, fronts, n_survive, memory_count
        )
        roi_indices, alpha_observations = self._select_region(
            F, fronts, n_survive, global_indices, memory_indices
        )

        survivor_indices = np.asarray(global_indices + roi_indices, dtype=int)
        if len(survivor_indices) != n_survive:
            raise RuntimeError("dual-channel survival did not fill the population")

        if alpha_observations:
            self.state.alpha = float(np.mean(alpha_observations))
        elif not self.use_adaptive_alpha:
            self.state.alpha = 0.5
        elif self.track_alpha_diagnostics:
            grades, projected = self.preference_model.preference(
                F[survivor_indices], update=False
            )
            nearest = _nearest_distance(projected)
            finite = nearest[np.isfinite(nearest)]
            scale = (
                1.0
                if len(finite) == 0
                else float(np.quantile(finite, 0.9)) + 1.0e-12
            )
            diversity = np.clip(nearest / scale, 0.0, 1.0)
            diversity[~np.isfinite(diversity)] = 1.0
            self.state.alpha = balanced_alpha(grades, diversity)
        if self.track_alpha_diagnostics:
            self.state.alpha_history.append(self.state.alpha)
        self.state.global_count_history.append(len(global_indices))
        self.state.roi_count_history.append(len(roi_indices))

        result = pop[survivor_indices]
        result.set("rank", rank[survivor_indices])
        result.set("crowding", crowding[survivor_indices])
        grades, projected = self.preference_model.preference(
            result.get("F"), update=False
        )
        result.set("pref", grades)
        result.set("v", projected)
        return result


def build_pnsga2a_dual_channel_experimental(
    centers,
    spreads,
    *,
    pop_size: int,
    pressure: int = 3,
    mating_mode: str = "fixed",
    roi_score_mode: str = "compound",
    roi_selector: str = "greedy",
    active_archive_memory: bool = True,
    archive_ratio: float = 1.0,
    target_oversample: int = 1,
    m2_exact_hv: bool = False,
    m2_radius_mode: str = "unit",
    hv_mc_samples: int = 2048,
    hv_mc_rounds: int = 4,
    hv_mc_seed: int = 0,
    use_capacity_borrowing: bool = True,
    global_ratio: float = 0.5,
    robust_normalization: bool = True,
    use_scale_confidence: bool = True,
    prefix_targets: bool = False,
    track_fixed_diagnostics: bool = True,
    crossover=None,
    mutation=None,
    sampling=None,
    repair=None,
    eliminate_duplicates: bool = True,
) -> AlgorithmBundle:
    """Configure dual-channel variants for controlled comparisons.

    The paper configuration is set explicitly by build_dc_pnsga2_fixed.
    That configuration disables capacity borrowing and archive memory.
    """

    centers_array = np.asarray(centers, dtype=float)
    n_obj = int(centers_array.shape[1])
    if prefix_targets and (roi_selector != "targets" or use_capacity_borrowing
                           or len(centers_array) != 1):
        raise ValueError("Target prefixes require a single preference and fixed target-channel capacity.")
    prefix_capacity = None
    if prefix_targets:
        bounded_ratio = float(np.clip(global_ratio, 0.05, 0.95))
        prefix_capacity = pop_size - max(1, round(bounded_ratio * pop_size))
    normalizer = (
        RobustCurrentHyperplane(n_obj)
        if robust_normalization
        else DynamicHyperplane(
            n_obj=n_obj, freeze_after_first=False, history_mode="current"
        )
    )
    preference = GaussianPreference(centers, spreads, normalizer=normalizer)
    state = DualChannelState(use_scale_confidence=bool(use_scale_confidence))
    selection = PNSGA2ADualChannelTournament(
        preference,
        state,
        pressure=pressure,
        mating_mode=mating_mode,
        roi_score_mode=roi_score_mode,
        track_fixed_diagnostics=track_fixed_diagnostics,
    )
    survival = PNSGA2ADualChannelSurvival(
        preference,
        state,
        active_archive_memory=bool(active_archive_memory),
        protect_archive_channel=bool(active_archive_memory),
        roi_selector=roi_selector,
        archive_ratio=archive_ratio,
        target_oversample=target_oversample,
        m2_exact_hv=bool(m2_exact_hv),
        m2_radius_mode=m2_radius_mode,
        hv_mc_samples=hv_mc_samples,
        hv_mc_rounds=hv_mc_rounds,
        hv_mc_seed=hv_mc_seed,
        use_capacity_borrowing=bool(use_capacity_borrowing),
        global_ratio=global_ratio,
        prefix_capacity=prefix_capacity,
        record_inactive_archive=track_fixed_diagnostics,
        track_alpha_diagnostics=track_fixed_diagnostics,
    )
    crossover = SBX(prob=0.9, eta=20) if crossover is None else crossover
    mutation = PM(eta=20) if mutation is None else mutation
    sampling = FloatRandomSampling() if sampling is None else sampling
    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=sampling,
        selection=selection,
        crossover=crossover,
        mutation=mutation,
        survival=survival,
        repair=repair,
        eliminate_duplicates=bool(eliminate_duplicates),
    )
    archive_tag = (
        "off" if not active_archive_memory else f"{float(archive_ratio):.2f}"
    )
    algorithm.variant_name = (
        f"DC-PNSGA-II_mate-{mating_mode}_score-{roi_score_mode}"
        f"_roi-{roi_selector}_arch-{archive_tag}"
        f"_borrow-{int(bool(use_capacity_borrowing))}"
        f"_ng-{float(global_ratio):.3f}"
        f"_robust-{int(bool(robust_normalization))}_p{int(pressure)}"
    )
    algorithm.coordination_state = state
    return AlgorithmBundle(algorithm, None, preference)


def build_dc_pnsga2_fixed(centers, spreads, *, pop_size, sampling=None, **operators):
    """Build the paper's fixed 50/50 DC-PNSGA-II with reusable ROI targets."""
    return build_pnsga2a_dual_channel_experimental(
        centers, spreads, pop_size=pop_size, sampling=sampling, pressure=2,
        mating_mode="fixed", roi_score_mode="preference", roi_selector="targets",
        active_archive_memory=False, use_capacity_borrowing=False,
        m2_exact_hv=True, prefix_targets=True, track_fixed_diagnostics=False,
        **operators,
    )
