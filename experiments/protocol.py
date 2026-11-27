"""Matched search protocol and experiment I/O for Sections 3-5."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from pymoo.optimize import minimize
from threadpoolctl import threadpool_limits

from algorithms.baselines import moca_pd_ir, mpcep_ir
from algorithms.baselines.g_nsga2 import build_gnsga2, build_nsga2, build_rnsga2
from algorithms.baselines.nsga2_ph import build_nsga2_ph_2016
from algorithms.baselines.nsga3_loc import _matched_tournament, build_nsga3_loc
from algorithms.baselines.pareto_union import pareto_union
from algorithms.baselines.rnsga3 import build_rnsga3_matched
from algorithms.baselines.search_hv import SobolSearchHypervolume
from algorithms.dc_pnsga_ii import build_dc_pnsga2_fixed, build_pnsga2a_dual_channel_experimental
from algorithms.mating_ablation import install_mating
from algorithms.normalization import HyperplaneState
from metrics.indicators import EvaluationReference, unique_nondominated
from ._ir_protocol import CountedProblem, analytic_search_reference
from .reference_fronts import INSTANCES, problem_for, reference_front


POP_SIZE = 100
BUDGETS = {2: 25_000, 3: 50_000, 5: 100_000, 8: 100_000, 10: 100_000}
MAIN_SEEDS = tuple(range(20260721, 20260741))
SHORT_SEEDS = MAIN_SEEDS[:10]
DC = "DC-PNSGA-II"
NICHE = "DC-PNSGA-II-Niche"
PH = "NSGA-II-PH"
MOCA = "MOCA-PD-IR"
ONLINE = "MPCEP-Online-IR"
ORACLE = "MPCEP-IR-PF"
AGE = "AGE-MOEA-II"
PREFERENCE_ARMS = (DC, "NSGA-III-loc", MOCA, "R-NSGA-III", "R-NSGA-II", "g-NSGA-II", PH)
MAIN_ARMS = (*PREFERENCE_ARMS, "NSGA-II", AGE, ONLINE)
SHIFT_ARMS = (*PREFERENCE_ARMS, ONLINE)
MATING_VARIANTS = ("DC-PrefMate", "DC-GlobalMate", "DC-Isolated")
MECHANISM_KEYS = ("zdt1_m2", "zdt3_m2", "zdt4_m2", "dtlz1_m3", "dtlz2_m3",
                  "dtlz7_m3", "dtlz2_m5", "wfg1_m3", "wfg4_m3", "wfg6_m3")
SHIFT_KEYS = (*MECHANISM_KEYS, "dtlz2_m10", "wfg4_m10")
POSITIONS = (0.0, 0.5, 0.85)


def preference_for(n_obj, shift=0.0):
    """Construct Eq. (24)'s center, including the near-vertex timing case."""
    if shift > 0.95:
        center = np.full((1, n_obj), (1.0 - shift) / n_obj)
        center[0, 0] += shift
        return center, np.full_like(center, 0.20)
    center = np.full(n_obj, 1.0 / n_obj, dtype=float)
    vertex = np.zeros(n_obj, dtype=float)
    vertex[0] = 1.0
    mixed = (1.0 - shift) * center + shift * vertex
    mixed = np.maximum(mixed, 1.0e-6)
    mixed /= mixed.sum()
    return mixed.reshape(1, -1), np.full((1, n_obj), 0.20)


@lru_cache(maxsize=80)
def evaluation_reference(key, shift=0.0):
    center, spread = preference_for(INSTANCES[key].n_obj, shift)
    return EvaluationReference.build(reference_front(key), center, spread, roi_fraction=0.10)


def matched_initial(problem, seed):
    return np.random.default_rng(seed).uniform(
        np.asarray(problem.xl, dtype=float), np.asarray(problem.xu, dtype=float),
        size=(POP_SIZE, problem.n_var),
    )


@lru_cache
def _energy_template(n_obj):
    path = Path(__file__).resolve().with_name("reference_data") / "rnsga3_directions.json"
    return np.asarray(json.loads(path.read_text(encoding="utf-8"))[str(n_obj)], dtype=float)


def build_dc_variant(center, spread, initial, *, ratio=0.5, operator="targets", robust=True):
    if ratio == 0.5 and operator == "targets" and robust:
        return build_dc_pnsga2_fixed(center, spread, pop_size=POP_SIZE, sampling=initial).algorithm
    algorithm = build_pnsga2a_dual_channel_experimental(
        center, spread, pop_size=POP_SIZE, sampling=initial, pressure=2,
        mating_mode="fixed", roi_score_mode="preference", roi_selector="targets",
        active_archive_memory=False, use_capacity_borrowing=False, m2_exact_hv=True,
        prefix_targets=True, track_fixed_diagnostics=False, global_ratio=ratio,
        robust_normalization=robust,
    ).algorithm
    algorithm.survival.roi_selector = operator
    return algorithm


def fix_coordinates(algorithm, reference):
    normalizer = algorithm.survival.preference_model.normalizer
    span = reference.scale

    def observe(F):
        normalizer._state = HyperplaneState(
            reference.ideal, span, np.empty((0, F.shape[1])), normalizer.revision + 1,
        )
        return normalizer._state

    normalizer.observe = observe


def build_algorithm(arm, key, shift, initial, *, dc_options=None, fixed_coordinates=False):
    n_obj = INSTANCES[key].n_obj
    center, spread = preference_for(n_obj, shift)
    if arm in (DC, NICHE, *MATING_VARIANTS):
        options = dict(dc_options or {})
        if arm == NICHE:
            options["operator"] = "niche"
        algorithm = build_dc_variant(center, spread, initial, **options)
        if arm in MATING_VARIANTS:
            install_mating(algorithm, arm)
        if fixed_coordinates:
            fix_coordinates(algorithm, evaluation_reference(key, shift))
        return algorithm
    if arm == PH:
        return build_nsga2_ph_2016(center, spread, pop_size=POP_SIZE, sampling=initial).algorithm
    if arm == "NSGA-III-loc":
        return build_nsga3_loc(center, spread, initial)
    if arm == "NSGA-II":
        return build_nsga2(pop_size=POP_SIZE, sampling=initial, selection=_matched_tournament(2))
    if arm == AGE:
        from pymoo.algorithms.moo.age2 import AGEMOEA2

        return AGEMOEA2(pop_size=POP_SIZE, sampling=initial)
    front = reference_front(key)
    ideal = front.min(axis=0)
    aspiration = ideal + center.ravel() * (front.max(axis=0) - ideal)
    if arm == "R-NSGA-II":
        return build_rnsga2(aspiration, pop_size=POP_SIZE, epsilon=0.05, sampling=initial)
    if arm == "g-NSGA-II":
        return build_gnsga2(aspiration, pop_size=POP_SIZE, sampling=initial,
                            selection=_matched_tournament(2))
    if arm == "R-NSGA-III":
        return build_rnsga3_matched(aspiration, initial, _energy_template(n_obj))
    raise ValueError(f"Unknown arm: {arm}")


def _run_ir(arm, problem, key, seed, shift, initial, budget):
    m = problem.n_obj
    if arm == MOCA:
        ref = evaluation_reference(key)
        center, _ = preference_for(m, shift)
        counted = CountedProblem(problem, budget)
        result = moca_pd_ir.reproduce(
            counted, initial, counted.evaluate(initial), seed, np.zeros(m), center.ravel(),
            np.full(m, .003 if m == 2 else .002), np.full(m, .05 if m == 2 else .1),
            ref.ideal, ref.scale, pareto_union=pareto_union,
        )
        if result["n_eval"] != counted.actual_evaluations:
            raise RuntimeError("MOCA-PD evaluation accounting mismatch.")
        native = result["F"]
        _, front = moca_pd_ir.cap_output(result["X"], native, POP_SIZE, ref.ideal, ref.scale)
    else:
        if arm == ORACLE and m > 3:
            raise ValueError("The oracle-PF sensitivity protocol is restricted to two or three objectives.")
        search_reference = analytic_search_reference(key) if arm == ORACLE else None
        backend = SobolSearchHypervolume(m, 12, 19473) if m > 3 else None
        settings = mpcep_ir.Settings(population=POP_SIZE, generations=(budget - POP_SIZE + 199) // 200)
        result = mpcep_ir.reproduce(
            problem, search_reference, seed, settings, max_evaluations=budget,
            initial_X=initial, hv_backend=backend,
        )
        front, native = result["F"], result["archive_F"]
    return front, native, result["n_eval"]


def run_search(key, seed, arm, shift=0.0, budget=None, *, dc_options=None,
               fixed_coordinates=False, callback=None, instrument=None):
    problem = problem_for(key)
    budget = BUDGETS[problem.n_obj] if budget is None else budget
    if budget < POP_SIZE or budget % POP_SIZE:
        raise ValueError("The evaluation budget must be a positive multiple of 100.")
    started = perf_counter()
    initial = matched_initial(problem, seed)
    search_started = started
    initialization = 0.0
    native = None
    error = ""
    if arm in (MOCA, ONLINE, ORACLE):
        F, native, evaluations = _run_ir(arm, problem, key, seed, shift, initial, budget)
    else:
        algorithm = build_algorithm(arm, key, shift, initial, dc_options=dc_options,
                                    fixed_coordinates=fixed_coordinates)
        initialization = perf_counter() - started
        if instrument is not None:
            instrument(algorithm)
        search_started = perf_counter()
        options = {} if callback is None else {"callback": callback}
        try:
            result = minimize(problem, algorithm, ("n_eval", budget), seed=seed,
                              copy_algorithm=False, verbose=False, **options)
        except ZeroDivisionError as exc:
            if arm != AGE:
                raise
            # The formal analysis excludes failed AGE runs from complete rank blocks.
            error = f"{type(exc).__name__}: {exc}"
            F = np.empty((0, problem.n_obj))
        else:
            if len(result.pop) != POP_SIZE:
                raise RuntimeError(f"Unexpected final population for {key}/{seed}/{arm}.")
            if arm == "R-NSGA-III":
                F = result.pop.get("F")
            else:
                F = result.F
        evaluations = algorithm.evaluator.n_eval
    finished = perf_counter()
    if not error and (evaluations != budget or len(F) > POP_SIZE or not np.isfinite(F).all()
                      or (not len(F) and arm != MOCA)):
        raise RuntimeError(f"Invalid output for {key}/{seed}/{arm} at {evaluations} evaluations.")
    front = unique_nondominated(F) if len(F) else F
    record = dict(instance=key, seed=seed, arm=arm, shift=shift, n_obj=problem.n_obj,
                  n_var=problem.n_var, evaluations=evaluations, front_size=len(front),
                  degraded=bool(error), error=error, init_seconds=initialization,
                  search_seconds=finished - search_started,
                  total_seconds=initialization + finished - search_started)
    return front, native, record


def add_run_options(parser, *, keys, seeds, folder):
    parser.add_argument("--instances", nargs="+", choices=tuple(INSTANCES), default=tuple(keys),
                        help="Run only the specified instance keys.")
    parser.add_argument("--seeds", nargs="+", type=int, default=seeds,
                        help="Select paired seeds.")
    parser.add_argument("--budget", type=int, help="Override the FE budget for a pilot run.")
    parser.add_argument("--workers", type=int, default=1, help="Number of search worker processes.")
    default = Path(__file__).resolve().parents[1] / "outputs" / folder
    parser.add_argument("--output", type=Path, default=default, help="Directory for generated tables.")


def _one_thread():
    # Keep one BLAS/OpenMP thread per search worker.
    global _thread_limit
    _thread_limit = threadpool_limits(limits=1)


def execute_blocks(worker, jobs, workers):
    if workers < 1:
        raise ValueError("At least one worker is required.")
    if workers == 1:
        with threadpool_limits(limits=1):
            return [worker(job) for job in jobs]
    with ProcessPoolExecutor(max_workers=workers, initializer=_one_thread) as pool:
        return list(pool.map(worker, jobs))


def write_table(output, name, rows):
    output.mkdir(parents=True, exist_ok=True)
    table = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    path = output / f"{name}.csv"
    table.to_csv(path, index=False)
    print(f"{len(table):>5} rows  {path}", flush=True)
