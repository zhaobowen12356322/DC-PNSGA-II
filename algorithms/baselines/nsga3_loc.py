"""Local reference-direction niching with native NSGA-III operators."""

import numpy as np
from pymoo.algorithms.moo.nsga3 import NSGA3

from ..dc_pnsga_ii import preferred_reference_targets


def _matched_tournament(pressure: int):
    """NSGA-II rank-then-crowding tournament at an arbitrary pressure."""
    from pymoo.core.selection import Selection

    class MatchedTournament(Selection):
        def _do(self, problem, pop, n_select, n_parents=2, **kwargs):
            rank = np.asarray(pop.get("rank"), dtype=float)
            crowding = np.asarray(pop.get("crowding"), dtype=float)
            rng = kwargs.get("random_state", np.random.default_rng())
            out = np.empty((n_select, n_parents), dtype=int)
            size = min(pressure, len(pop))
            for row in range(n_select):
                for column in range(n_parents):
                    pool = np.asarray(
                        rng.choice(len(pop), size=size, replace=False), dtype=int
                    )
                    best = int(pool[0])
                    for candidate in pool[1:]:
                        candidate = int(candidate)
                        if rank[candidate] != rank[best]:
                            best = candidate if rank[candidate] < rank[best] else best
                        elif crowding[candidate] != crowding[best]:
                            best = (
                                candidate
                                if crowding[candidate] > crowding[best]
                                else best
                            )
                        else:
                            best = min(candidate, best)
                    out[row, column] = best
            return out

    return MatchedTournament()



def build_nsga3_loc(center, spreads, initial):
    POP_SIZE = len(initial)
    TOURNAMENT_PRESSURE = 2
    directions = preferred_reference_targets(
        center, spreads, POP_SIZE, oversample=20, seed=1
    )
    algorithm = NSGA3(
        ref_dirs=np.asarray(directions, dtype=float),
        pop_size=POP_SIZE,
        sampling=initial.copy(),
        selection=_matched_tournament(TOURNAMENT_PRESSURE),
    )
    algorithm.variant_name = "NSGA3_localised_reference_directions"
    return algorithm
