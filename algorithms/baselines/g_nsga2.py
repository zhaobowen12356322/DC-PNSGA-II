"""g-dominance survival and shared NSGA-II builders."""

from __future__ import annotations


from typing import List

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.rnsga2 import RNSGA2
from pymoo.core.survival import Survival
from pymoo.decomposition.tchebicheff import Tchebicheff
from pymoo.optimize import minimize


def _pareto_dominates(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.all(a <= b) and np.any(a < b))


def g_flag(point: np.ndarray, reference_point: np.ndarray) -> int:
    """Molina flag: one iff point and aspiration point are comparable."""
    point = np.asarray(point, dtype=float)
    reference_point = np.asarray(reference_point, dtype=float)
    return int(np.all(point <= reference_point) or np.all(point >= reference_point))


def g_dominates(a: np.ndarray, b: np.ndarray, reference_point: np.ndarray) -> bool:
    flag_a, flag_b = g_flag(a, reference_point), g_flag(b, reference_point)
    if flag_a != flag_b:
        return flag_a > flag_b
    return _pareto_dominates(a, b)


def _g_non_dominated_sort(F: np.ndarray, reference_point: np.ndarray) -> List[np.ndarray]:
    F = np.asarray(F, dtype=float)
    reference_point = np.asarray(reference_point, dtype=float)
    n = len(F)
    comparable = np.all(F <= reference_point[None, :], axis=1) | np.all(
        F >= reference_point[None, :], axis=1
    )
    pareto = np.all(F[:, None, :] <= F[None, :, :], axis=2) & np.any(
        F[:, None, :] < F[None, :, :], axis=2
    )
    dominates = (comparable[:, None] > comparable[None, :]) | (
        (comparable[:, None] == comparable[None, :]) & pareto
    )
    np.fill_diagonal(dominates, False)
    dominated_count = np.sum(dominates, axis=0, dtype=int)
    fronts: List[np.ndarray] = []
    current = np.where(dominated_count == 0)[0]
    assigned = np.zeros(n, dtype=bool)
    while len(current):
        fronts.append(current)
        assigned[current] = True
        dominated_count -= np.sum(dominates[current], axis=0, dtype=int)
        current = np.where((dominated_count == 0) & ~assigned)[0]
    return fronts


def _crowding_distance(F: np.ndarray) -> np.ndarray:
    n, m = F.shape
    if n <= 2:
        return np.full(n, np.inf)
    crowding = np.zeros(n, dtype=float)
    for objective in range(m):
        order = np.argsort(F[:, objective], kind="mergesort")
        crowding[order[0]] = crowding[order[-1]] = np.inf
        span = F[order[-1], objective] - F[order[0], objective]
        if span <= 1.0e-32:
            continue
        interior = order[1:-1]
        crowding[interior] += (
            F[order[2:], objective] - F[order[:-2], objective]
        ) / span
    return crowding / m


class GNSGA2Survival(Survival):
    def __init__(self, reference_point) -> None:
        # Engineering comparisons can include physical and surrogate-support
        # constraints.  Apply g-dominance only to feasible solutions and let
        # pymoo rank any infeasible remainder by constraint violation.
        super().__init__(filter_infeasible=True)
        self.reference_point = np.asarray(reference_point, dtype=float)

    def _do(self, problem, pop, n_survive, **kwargs):
        F = np.asarray(pop.get("F"), dtype=float)
        if F.shape[1] != len(self.reference_point):
            raise ValueError("g-NSGA-II reference point has the wrong dimension")
        fronts = _g_non_dominated_sort(F, self.reference_point)
        survivors: List[int] = []
        selected_ranks: List[int] = []
        selected_crowding: List[float] = []
        for rank, front in enumerate(fronts):
            crowding = _crowding_distance(F[front])
            remaining = n_survive - len(survivors)
            if len(front) > remaining:
                order = np.argsort(-crowding, kind="mergesort")[:remaining]
                chosen = front[order]
                chosen_crowding = crowding[order]
            else:
                chosen = front
                chosen_crowding = crowding
            survivors.extend(chosen.tolist())
            selected_ranks.extend([rank] * len(chosen))
            selected_crowding.extend(chosen_crowding.tolist())
            if len(survivors) >= n_survive:
                break
        result = pop[np.asarray(survivors, dtype=int)]
        result.set("rank", np.asarray(selected_ranks, dtype=int))
        result.set("crowding", np.asarray(selected_crowding, dtype=float))
        return result


def build_nsga2(*, pop_size: int, **kwargs):
    """Canonical elitist NSGA-II baseline of Deb et al. (2002)."""
    algorithm = NSGA2(
        pop_size=pop_size,
        eliminate_duplicates=True,
        **kwargs,
    )
    algorithm.variant_name = "NSGA2_2002"
    return algorithm


def build_rnsga2(reference_point, *, pop_size: int, epsilon: float = 0.05, **kwargs):
    reference_point = np.asarray(reference_point, dtype=float).reshape(1, -1)
    algorithm = RNSGA2(
        ref_points=reference_point,
        pop_size=pop_size,
        epsilon=epsilon,
        normalization="front",
        extreme_points_as_reference_points=False,
        **kwargs,
    )
    algorithm.variant_name = "RNSGA2_2006"
    return algorithm


def build_gnsga2(
    reference_point,
    *,
    pop_size: int,
    eliminate_duplicates: bool = True,
    **kwargs,
):
    algorithm = NSGA2(
        pop_size=pop_size,
        survival=GNSGA2Survival(reference_point),
        eliminate_duplicates=bool(eliminate_duplicates),
        **kwargs,
    )
    algorithm.variant_name = "gNSGA2_2009"
    return algorithm
