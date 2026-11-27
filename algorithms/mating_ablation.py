"""Frozen single-factor mating variants."""

import numpy as np
from pymoo.core.mating import Mating
from pymoo.core.population import Population

from .dc_pnsga_ii import PNSGA2ADualChannelTournament, _choice_without_replacement


class MatingTournament(PNSGA2ADualChannelTournament):
    """Apply one frozen comparator to both sides of a tournament mating."""

    def __init__(self, original, *, preference_mating):
        super().__init__(original.preference_model, original.state, pressure=original.pressure,
                         roi_score_mode="preference", track_fixed_diagnostics=False)
        self.preference_mating = preference_mating

    def _do(self, problem, pop, n_select, n_parents=2, *, channel=None, random_state, **kwargs):
        n_global = self.state.global_count_history[-1]
        n_region = self.state.roi_count_history[-1]
        n_survivors = n_global + n_region
        survivors = pop[:n_survivors]
        grades, projected = self.preference_model.preference(survivors.get("F"), update=False)
        survivors.set("pref", grades)
        survivors.set("v", projected)
        rank = survivors.get("rank")
        use_preference = self.preference_mating if channel is None else channel == "regional"
        scores = grades if use_preference else survivors.get("crowding")
        first = n_global if channel == "regional" else 0
        size = n_global if channel == "global" else n_survivors - first
        parents = np.empty((n_select, n_parents), dtype=int)
        for index in np.ndindex(parents.shape):
            contestants = first + _choice_without_replacement(random_state, size, self.pressure)
            parents[index] = min(contestants, key=lambda i: (rank[i], -scores[i], i))
        return parents



class IsolatedMating(Mating):
    """Fill 50 distinct offspring per channel using the native pymoo infill loop."""

    def do(self, problem, pop, n_offsprings, random_state=None, n_max_iterations=None, **kwargs):
        state = self.selection.state
        if (n_offsprings, len(pop), state.global_count_history[-1], state.roi_count_history[-1]) != (
            100, 100, 50, 50
        ):
            raise RuntimeError("Isolation requires the default 50/50 parent and offspring quotas.")
        options = dict(random_state=random_state, n_max_iterations=n_max_iterations, **kwargs)
        global_off = super().do(problem, pop, 50, channel="global", **options)
        # Keep the full parent pool in both duplicate checks. Previously accepted
        # global offspring are additional exclusions, never tournament candidates.
        regional_off = super().do(problem, Population.merge(pop, global_off), 50,
                                  channel="regional", **options)
        if len(global_off) != 50 or len(regional_off) != 50:
            raise RuntimeError("A parent channel could not fill its offspring quota after duplicate elimination.")
        return Population.merge(global_off, regional_off)



def install_mating(algorithm, arm):
    original = algorithm.mating
    selection = MatingTournament(original.selection, preference_mating=arm == "DC-PrefMate")
    if arm == "DC-Isolated":
        algorithm.mating = IsolatedMating(
            selection, original.crossover, original.mutation, repair=original.repair,
            eliminate_duplicates=original.eliminate_duplicates,
            n_max_iterations=original.n_max_iterations,
        )
    else:
        original.selection = selection
