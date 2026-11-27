"""Stable first front of two individually unique, nondominated sets."""

import numpy as np
from numba import njit


@njit(cache=False)
def pareto_union(new, archived):
    n, m = new.shape
    keep = np.ones(n + len(archived), dtype=np.bool_)
    for i in range(n):
        for a in range(len(archived)):
            new_better = False
            old_better = False
            for j in range(m):
                new_better |= new[i, j] < archived[a, j]
                old_better |= new[i, j] > archived[a, j]
                if new_better and old_better:
                    break
            if not old_better:
                # The concatenation starts with new, so keep its duplicate.
                keep[n + a] = False
            elif not new_better:
                keep[i] = False
                # A point dominated by the archive cannot dominate another
                # point of the same nondominated archive.
                break
    return np.flatnonzero(keep)
