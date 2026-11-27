"""Coordinate diagnostics and stage timing from the paper protocol."""

from functools import lru_cache
from time import perf_counter, perf_counter_ns

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp

from algorithms.truncation import hit_and_run


MODULES = ("nds", "normalization", "global", "regional", "mating", "genetic", "evaluation")
TRACE_COLUMNS = (
    "generation", "evaluations", "global_slots", "scale_error", "projection_error",
    "anchor_gap", "ideal_error", "membership_disagreement", "eval_roi_share",
    "projection_error_reference_scale", "projection_error_reference_ideal",
)


def project(F, ideal, scale):
    normalized = np.maximum(F - ideal, 0.0) / scale
    totals = normalized.sum(axis=1, keepdims=True)
    return np.divide(normalized, totals, out=np.full_like(normalized, 1.0 / F.shape[1]),
                     where=totals > 1e-12)



@lru_cache(maxsize=1)
def true_scales():
    zdt3 = minimize_scalar(lambda x: 1 - np.sqrt(x) - x * np.sin(10 * np.pi * x),
                           bounds=(0.82, 0.87), method="bounded",
                           options={"xatol": 1e-14})
    dtlz7 = minimize_scalar(lambda x: -x * (1 + np.sin(3 * np.pi * x)),
                            bounds=(0.8, 0.9), method="bounded",
                            options={"xatol": 1e-14})
    assert zdt3.success and dtlz7.success
    return {"zdt1_m2": [1, 1], "zdt3_m2": [zdt3.x, 1 - zdt3.fun], "zdt4_m2": [1, 1],
            "dtlz1_m3": [0.5] * 3, "dtlz2_m3": [1] * 3, "dtlz2_m5": [1] * 5,
            "dtlz7_m3": [dtlz7.x, dtlz7.x, -2 * dtlz7.fun],
            "wfg1_m3": [2, 4, 6], "wfg4_m3": [2, 4, 6], "wfg6_m3": [2, 4, 6]}



class Trace:
    def __init__(self, key, reference):
        self.reference = reference
        self.scales_true = np.array(true_scales()[key])
        self.anchors = reference.normalize_global(
            reference.global_front[np.argmax(reference.global_front, axis=0)])
        self.trace = []
        self.scales = []
        self.ideals = []

    def __call__(self, algorithm):
        pop = algorithm.pop
        F = pop.get("F")
        state = algorithm.survival.preference_model.normalizer.state
        ref = self.reference
        actual = pop.get("v")
        expected = project(F, ref.ideal, ref.scale)
        members = ref.roi_mask(F)
        self.trace.append((
            algorithm.n_gen, algorithm.evaluator.n_eval,
            algorithm.coordination_state.global_count_history[-1],
            np.abs(state.extreme_scale / self.scales_true - 1).mean(),
            np.linalg.norm(actual - expected, axis=1).mean(),
            cdist(self.anchors, ref.normalize_global(F)).min(axis=1).mean(),
            np.abs((state.ideal - ref.ideal) / ref.scale).mean(),
            np.mean((pop.get("pref") >= ref.roi_grade_threshold - 1e-12) != members),
            members.mean(),
            np.linalg.norm(project(F, state.ideal, ref.scale) - expected, axis=1).mean(),
            np.linalg.norm(project(F, ref.ideal, state.extreme_scale) - expected, axis=1).mean(),
        ))
        self.scales.append(state.extreme_scale.copy())
        self.ideals.append(state.ideal.copy())



class Profile:
    def __init__(self):
        self.nanos = dict.fromkeys(MODULES, 0)

    def _timed(self, instance, attribute, section):
        original = getattr(instance, attribute)

        def measured(*args, **kwargs):
            started = perf_counter_ns()
            try:
                return original(*args, **kwargs)
            finally:
                self.nanos[section] += perf_counter_ns() - started

        setattr(instance, attribute, measured)

    def __call__(self, algorithm):
        survival = algorithm.survival
        self._timed(survival.nds, "do", "nds")
        self._timed(survival.preference_model.normalizer, "observe", "normalization")
        self._timed(survival, "_select_global", "global")
        self._timed(survival, "_select_region", "regional")
        self._timed(algorithm.mating.selection, "do", "mating")
        self._timed(algorithm.mating.crossover, "do", "genetic")
        self._timed(algorithm.mating.mutation, "do", "genetic")
        self._timed(algorithm.evaluator, "eval", "evaluation")



def sample_diagnostics():
    rows = []
    for m in (4, 5, 8, 10):
        for position in (0.0, 0.5, 0.85, 0.99, 1.0):
            c = np.full(m, (1.0 - position) / m)
            c[0] += position
            s = np.full_like(c, 0.2)
            short = None
            times = []
            for seed in range(3):
                start = perf_counter()
                points = hit_and_run(c, s, 2000, steps=100, seed=seed)
                times.append(1000 * (perf_counter() - start))
                if seed == 0:
                    short = points
            longer = hit_and_run(c, s, 2000, steps=1500, seed=17)
            sr = np.linalg.norm((short - c) / s, axis=1)
            lr = np.linalg.norm((longer - c) / s, axis=1)
            bb = ((short >= 0).all(axis=1) & (np.abs(short.sum(axis=1) - 1) <= 1e-12)
                  & (sr <= 1 + 1e-10))
            assert bb.all() and len(np.unique(short, axis=0)) == 2000
            rows.append(dict(n_obj=m, preference_position=position, chains=2000,
                             steps=100, comparison_steps=1500, feasible=int(bb.sum()),
                             sampler_ms=float(np.median(times)),
                             first_mean_short=short[:, 0].mean(), first_mean_long=longer[:, 0].mean(),
                             ks_first=ks_2samp(short[:, 0], longer[:, 0]).statistic,
                             ks_radius=ks_2samp(sr, lr).statistic))
    return rows



def geometry_probe():
    rows = []
    for m in (3, 5, 8, 10):
        settings = (0.0, 0.50, 0.85, 0.99)
        centers = [np.full(m, (1-lam)/m) for lam in settings]
        for center, lam in zip(centers, settings):
            center[0] += lam
        rng = np.random.default_rng(m)
        counts = np.zeros(len(settings), dtype=int)
        for _ in range(200):
            draw = rng.dirichlet(np.ones(m), size=10_000)
            for i, center in enumerate(centers):
                counts[i] += np.count_nonzero(np.sum((draw - center)**2, axis=1) <= 0.2**2)
        rows.extend(dict(n_obj=m, preference_position=lam, seed=m, drawn=2_000_000,
                         inside=int(count), percent=float(count / 20_000))
                    for lam, count in zip(settings, counts))
    return rows
