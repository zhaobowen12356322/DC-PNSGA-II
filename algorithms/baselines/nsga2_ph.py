"""The journal P-NSGA-II of Narukawa et al. (2016), DOI 10.1007/s00500-015-1674-9."""

from __future__ import annotations

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.survival import Survival
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from scipy.spatial.distance import cdist

from .._shared import AlgorithmBundle, PNSGA2_2014_Tournament
from ..normalization import DynamicHyperplane, GaussianPreference, HyperplaneState


def _extreme_indices(F, ideal):
    """Minimize the one-axis ASF for every axis, returning first ties."""
    shifted = F - ideal
    axes = np.argmax(shifted, axis=1)
    rows = np.arange(len(F))
    largest = shifted[rows, axes]
    shifted[rows, axes] = 0.0
    off_axis = largest / 1e-6
    on_axis = np.maximum(largest, np.max(shifted, axis=1) / 1e-6)

    # Relative to putting 1e-6 on every axis, only giving unit weight to
    # a row's largest coordinate can reduce that row's ASF.
    first = int(np.argmin(off_axis))
    best = np.full(F.shape[1], off_axis[first])
    np.minimum.at(best, axes, on_axis)
    indices = np.where(best < off_axis[first], len(F), first)
    ties = on_axis == best[axes]
    np.minimum.at(indices, axes[ties], rows[ties])
    return indices


class PH2016Hyperplane(DynamicHyperplane):
    """Historical ideal and ASF extrema over optimizer-observed objectives."""

    def __init__(self, n_obj):
        super().__init__(n_obj=n_obj, history_mode="current")
        self._observations = []

    def observe(self, F):
        F = self._validate_objectives(F)
        state = self._state
        minimum = F.min(axis=0)
        ideal = minimum if state is None else np.minimum(state.ideal, minimum)
        self._observations.append(F.copy())
        if state is None or np.any(ideal != state.ideal):
            observed = np.concatenate(self._observations)
            extremes = observed[_extreme_indices(observed, ideal)]
        else:
            extremes = F[_extreme_indices(F, ideal)]
            # An unchanged ideal preserves the ASF scores of all past rows.
            # Earlier observations keep precedence when scores tie.
            weights = np.full((self.n_obj, self.n_obj), 1e-6)
            np.fill_diagonal(weights, 1.0)
            previous = np.max((state.extreme_vectors - ideal) / weights, axis=1)
            current = np.max((extremes - ideal) / weights, axis=1)
            extremes = np.where((current < previous)[:, None], extremes, state.extreme_vectors)

        scale = np.diag(extremes - ideal).copy()
        observed_range = np.max(F - ideal, axis=0)
        scale = np.maximum(np.where(scale > self.eps, scale, observed_range), self.eps)
        self._state = HyperplaneState(ideal, scale, extremes, self.revision + 1)
        return self._state


def _truncate_allowable_radius(projected, grades, need, rng):
    """Remove a uniform random violator or a nearest-neighbor minimizer."""
    if need < 0 or need > len(projected):
        raise ValueError("Requested survivor count is outside the splitting front.")
    if need == 0 or need == len(projected):
        return np.arange(need, dtype=int)
    distances = cdist(projected, projected, metric="sqeuclidean")
    np.fill_diagonal(distances, np.inf)
    radii_squared = np.square(1.0 - grades)
    rows = np.arange(len(projected))
    active = np.ones(len(projected), dtype=bool)
    neighbor = distances.argmin(axis=1)
    nearest = distances[rows, neighbor]

    for _ in range(len(projected) - need):
        # The first violator in a uniformly shuffled scan is uniform over
        # all violators, so there is no need to examine them in random order.
        eligible = np.flatnonzero(active & (radii_squared > nearest))
        if not len(eligible):
            eligible = np.flatnonzero(active & (nearest == nearest[active].min()))
        removed = int(rng.choice(eligible))
        active[removed] = False
        distances[:, removed] = np.inf
        affected = np.flatnonzero(active & (neighbor == removed))
        if len(affected):
            neighbor[affected] = distances[affected].argmin(axis=1)
            nearest[affected] = distances[affected, neighbor[affected]]
    return np.flatnonzero(active)


class PH2016Survival(Survival):
    """Rank first, then apply Section 4.3 of the journal paper on the last front."""

    def __init__(self, preference):
        super().__init__(filter_infeasible=True)
        self.preference_model = preference
        self.nds = NonDominatedSorting()

    def _do(self, problem, pop, n_survive, random_state=None, **kwargs):
        F = np.asarray(pop.get("F"), dtype=float)
        grades, projected = self.preference_model.preference(F, update=True)
        fronts = self.nds.do(F, n_stop_if_ranked=n_survive)
        survivors = np.empty(n_survive, dtype=int)
        ranks = np.empty(n_survive, dtype=int)
        filled = 0
        for rank, front in enumerate(fronts):
            remaining = n_survive - filled
            if len(front) > remaining:
                front = front[_truncate_allowable_radius(
                    projected[front], grades[front], remaining, random_state
                )]
            stop = filled + len(front)
            survivors[filled:stop] = front
            ranks[filled:stop] = rank
            filled = stop

        result = pop[survivors]
        result.set("rank", ranks, "pref", grades[survivors], "v", projected[survivors])
        return result


def build_nsga2_ph_2016(centers, spreads, *, pop_size, sampling=None, crossover=None, mutation=None):
    """Build journal NSGA-II-PH with Table 1's native SBX and PM defaults."""
    n_obj = np.asarray(centers).shape[-1]
    preference = GaussianPreference(centers, spreads, normalizer=PH2016Hyperplane(n_obj))
    # Section 4.3 specifies environmental selection. Use the benchmark's
    # common rank-then-preference mating rule for both PH versions.
    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=FloatRandomSampling() if sampling is None else sampling,
        crossover=SBX(prob=1.0, eta=15) if crossover is None else crossover,
        mutation=PM(prob=1.0, eta=20) if mutation is None else mutation,
        selection=PNSGA2_2014_Tournament(preference),
        survival=PH2016Survival(preference),
        eliminate_duplicates=True,
    )
    algorithm.variant_name = "NSGA2_PH_2016"
    return AlgorithmBundle(algorithm, None, preference)
