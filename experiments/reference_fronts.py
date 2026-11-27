"""Benchmark instances, reference generation and preregistered evaluation grids."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from pymoo.problems import get_problem
from pymoo.util.ref_dirs import get_reference_directions


# Objective counts beyond this use Monte Carlo hypervolume.
EXACT_HV_MAX_OBJECTIVES = 3
REFERENCE_FRONT_CAP = 2000
MC_HV_SAMPLES = 200_000
MC_HV_CHUNK = 20_000

# Das-Dennis partitions chosen so the reference front stays informative
# without exploding combinatorially.
_PARTITIONS: Dict[int, Tuple[int, ...]] = {
    3: (50,),
    5: (10,),
    8: (5, 4),
    10: (4, 3),
}


@dataclass(frozen=True)
class Instance:
    key: str
    family: str
    problem_name: str
    n_obj: int

    @property
    def label(self) -> str:
        return f"{self.problem_name}_m{self.n_obj}"


def build_instances() -> list[Instance]:
    instances: list[Instance] = []
    for index in (1, 2, 3, 4, 6):
        instances.append(Instance(f"zdt{index}_m2", "ZDT", f"zdt{index}", 2))
    for index in range(1, 8):
        instances.append(Instance(f"dtlz{index}_m3", "DTLZ", f"dtlz{index}", 3))
    for index in (1, 2, 3, 4):
        for n_obj in (5, 8, 10):
            instances.append(
                Instance(f"dtlz{index}_m{n_obj}", "DTLZ", f"dtlz{index}", n_obj)
            )
    for index in range(1, 10):
        instances.append(Instance(f"wfg{index}_m3", "WFG", f"wfg{index}", 3))
    for index in (4, 6, 7):
        for n_obj in (5, 10):
            instances.append(
                Instance(f"wfg{index}_m{n_obj}", "WFG", f"wfg{index}", n_obj)
            )
    return instances


def make_wide_problem(instance: Instance):
    name = instance.problem_name
    if name.startswith("zdt"):
        return get_problem(name)
    if name.startswith("dtlz"):
        return get_problem(name, n_obj=instance.n_obj)
    if name.startswith("wfg"):
        # Standard WFG scaling: k position-related variables with k = 2(m-1),
        # and l = 20 distance-related variables.
        position = 2 * (instance.n_obj - 1)
        distance = 20
        return get_problem(
            name,
            n_var=position + distance,
            n_obj=instance.n_obj,
            k=position,
            l=distance,
        )
    raise ValueError(f"unsupported instance: {instance.key}")


def _thin(front: np.ndarray, cap: int, seed: int = 0) -> np.ndarray:
    """Subsample deterministically; the tolerance-unique pass is quadratic."""
    front = np.asarray(front, dtype=float)
    if len(front) <= cap:
        return front
    order = np.lexsort(front.T[::-1])
    positions = np.linspace(0, len(order) - 1, cap).round().astype(int)
    return front[order[np.unique(positions)]]


def wide_reference_front(instance: Instance, problem) -> np.ndarray:
    if instance.problem_name.startswith("zdt"):
        try:
            front = problem.pareto_front(n_pareto_points=1000)
        except TypeError:
            front = problem.pareto_front()
        return _thin(np.asarray(front, dtype=float), REFERENCE_FRONT_CAP)

    last_error: Exception | None = None
    for partitions in _PARTITIONS.get(instance.n_obj, (12,)):
        try:
            directions = get_reference_directions(
                "das-dennis", instance.n_obj, n_partitions=partitions
            )
            front = np.asarray(
                problem.pareto_front(ref_dirs=directions), dtype=float
            )
            if front.ndim == 2 and len(front):
                return _thin(front, REFERENCE_FRONT_CAP)
        except Exception as error:  # noqa: BLE001 - fall through to the next size
            last_error = error
    try:
        front = np.asarray(problem.pareto_front(), dtype=float)
        if front.ndim == 2 and len(front):
            return _thin(front, REFERENCE_FRONT_CAP)
    except Exception as error:  # noqa: BLE001
        last_error = error
    raise RuntimeError(
        f"could not build a reference front for {instance.key}: {last_error}"
    )

# Evaluation references use the original benchmark constructors. For DTLZ1
# with more than three objectives, the search uses five distance variables.
INSTANCES = {instance.key: instance for instance in build_instances()}


def problem_for(key):
    instance = INSTANCES[key]
    if instance.problem_name == "dtlz1" and instance.n_obj > 3:
        return get_problem("dtlz1", n_var=instance.n_obj + 4, n_obj=instance.n_obj)
    return make_wide_problem(instance)


@lru_cache(maxsize=None)
def _wfg_fixture(n_obj):
    path = Path(__file__).resolve().with_name("reference_data") / f"wfg_m{n_obj}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def generate_reference_front(key):
    """Generate a fresh reference sample; WFG uses a fixed explicit RNG."""
    instance = INSTANCES[key]
    problem = make_wide_problem(instance)
    if instance.family == "WFG":
        original = problem._rand_optimal_position
        state = np.random.default_rng(0)
        problem._rand_optimal_position = lambda n: original(n, random_state=state)
    return wide_reference_front(instance, problem)


@lru_cache(maxsize=None)
def reference_front(key):
    instance = INSTANCES[key]
    if instance.family == "WFG":
        front = np.asarray(_wfg_fixture(instance.n_obj)[key], dtype=float)
    else:
        front = generate_reference_front(key)
    front.setflags(write=False)
    return front
