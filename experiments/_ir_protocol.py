"""Benchmark adapters for the independent reproductions."""

import numpy as np
from pymoo.util.ref_dirs import get_reference_directions
from scipy.optimize import brentq, minimize_scalar
from scipy.stats.qmc import Sobol

from algorithms.baselines import moca_pd_ir as moca_pd, mpcep_ir as mpcep
from .reference_fronts import problem_for

SEED = 16381


class CountedProblem:
    def __init__(self, problem, budget):
        self.problem = problem
        self.budget = budget
        self.n_obj = problem.n_obj
        self.xl, self.xu = problem.xl, problem.xu
        self.actual_evaluations = 0

    @property
    def remaining(self):
        return self.budget - self.actual_evaluations

    def evaluate(self, X):
        if not 0 < len(X) <= self.remaining or np.any((X < self.xl) | (X > self.xu)):
            raise ValueError('Invalid MOCA-PD batch or FE budget exhausted')
        F = self.problem.evaluate(X)
        if F.shape != (len(X), self.n_obj) or not np.isfinite(F).all():
            raise RuntimeError('Invalid objective values')
        self.actual_evaluations += len(X)
        return F



def analytic_search_reference(key):
    """Independent search-only sampling of the known benchmark front."""
    p = problem_for(key)
    if key.startswith('zdt'):
        count = 607
        arg = {'n_points': count} if key.startswith('zdt3') else {'n_pareto_points': count}
        return p.pareto_front(**arg)
    if key.startswith('wfg'):
        X = Sobol(p.k, scramble=True, seed=SEED).random_base2(12)
        if key.startswith('wfg1'):
            X = X**50
        X = p._positional_to_optimal(X)
        F = np.vstack((p.evaluate(X), p.evaluate(p._calc_pareto_set_extremes())))
        F = F[mpcep.nondominated_indices(F)]
        _, F = moca_pd.cap_output(F, F, 607, scale=2 * np.arange(1, p.n_obj + 1))
        return F
    if key.startswith(('dtlz5', 'dtlz6')):
        X = np.zeros((607, p.n_var)) if key.startswith('dtlz6') else np.full((607, p.n_var), 0.5)
        X[:, 0] = np.linspace(0, 1, len(X))
        return p.evaluate(X)
    if key.startswith('dtlz7'):
        term = lambda x: x * (1 + np.sin(3 * np.pi * x))
        end1 = minimize_scalar(lambda x: -term(x), bounds=(0.1, 0.4), method='bounded').x
        end2 = minimize_scalar(lambda x: -term(x), bounds=(0.7, 0.98), method='bounded').x
        start2 = brentq(lambda x: term(x) - term(end1), 0.56, 0.76)
        fractions = Sobol(2, scramble=True, seed=SEED).random_base2(10)
        split = end1 / (end1 + end2 - start2)
        X = np.zeros((len(fractions), p.n_var))
        X[:, :2] = np.where(fractions < split, fractions * end1 / split,
                            start2 + (fractions - split) * (end2 - start2) / (1 - split))
        return p.evaluate(X)
    return p.pareto_front(ref_dirs=get_reference_directions('das-dennis', 3, n_partitions=36))
