"""Population-matched, single-aspiration R-NSGA-III on pymoo 0.6.1.6."""

import numpy as np
from pymoo.algorithms.moo.rnsga3 import RNSGA3
from pymoo.util.ref_dirs import get_reference_directions


def energy_directions(n_obj, pop_size, *, seed):
    """Reserve the slots for extreme rays appended by native survival."""
    return get_reference_directions("energy", n_obj, pop_size - n_obj, seed=seed)


def build_rnsga3_matched(aspiration, initial, directions):
    aspiration = np.asarray(aspiration, dtype=float).reshape(1, -1)
    n_obj = aspiration.shape[1]
    pop_size = len(initial)
    directions = np.asarray(directions, dtype=float)
    if (directions.shape != (pop_size - n_obj, n_obj)
            or not np.isfinite(directions).all() or np.any(directions < 0)
            or not np.allclose(directions.sum(axis=1), 1.0)
            or len(np.unique(directions, axis=0)) != len(directions)):
        raise ValueError("Expected N-m distinct unit-simplex directions for one aspiration point.")

    # pymoo's constructor builds a Das-Dennis template internally. Build with
    # a valid one-division template, then supply the energy template before setup.
    algorithm = RNSGA3(
        ref_points=aspiration, pop_per_ref_point=n_obj, mu=0.05,
        sampling=initial.copy(), n_offsprings=pop_size,
    )
    algorithm.survival.aspiration_ref_dirs = directions.copy()
    algorithm.survival.ref_dirs = algorithm.survival.aspiration_ref_dirs
    algorithm.pop_size = pop_size
    return algorithm
