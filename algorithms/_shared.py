"""Shared algorithm bundle and preference tournament."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.callback import Callback
from pymoo.core.selection import Selection


def _rng_choice(rng, n: int, size: int) -> np.ndarray:
    if hasattr(rng, "choice"):
        return np.asarray(rng.choice(n, size=size, replace=False), dtype=int)
    return np.asarray(np.random.choice(n, size=size, replace=False), dtype=int)



class PNSGA2_2014_Tournament(Selection):
    """Paper binary tournament: non-domination rank, then preference grade."""

    def __init__(self, preference: GaussianPreference) -> None:
        super().__init__()
        self.preference_model = preference
        self.pressure = 2

    def _do(self, problem, pop, n_select, n_parents=2, **kwargs):
        F = np.asarray(pop.get("F"), dtype=float)
        rank = np.asarray(pop.get("rank"), dtype=int)
        # The paper updates the hyperplane once from the merged parent and
        # offspring population during survival.  Tournament selection reads
        # that state; rebuilding it from parents alone causes coordinate
        # oscillation within every generation.
        grade, V = self.preference_model.preference(F, update=False)
        pop.set("pref", grade)
        pop.set("v", V)
        rng = kwargs.get("random_state", np.random)
        parents = np.empty((n_select, n_parents), dtype=int)

        for i in range(n_select):
            for j in range(n_parents):
                a, b = _rng_choice(rng, len(pop), 2)
                if rank[a] < rank[b]:
                    winner = a
                elif rank[b] < rank[a]:
                    winner = b
                elif grade[a] > grade[b]:
                    winner = a
                elif grade[b] > grade[a]:
                    winner = b
                else:
                    winner = min(a, b)
                parents[i, j] = winner
        return parents



@dataclass
class AlgorithmBundle:
    algorithm: NSGA2
    callback: Optional[Callback]
    preference: GaussianPreference
