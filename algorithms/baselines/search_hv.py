"""Fixed scrambled Sobol search hypervolume for the MPCEP many-objective extension."""

from functools import lru_cache

import numpy as np
from numba import njit
from scipy.stats.qmc import Sobol


@njit(cache=False)
def _popcount(value):
    value -= (value >> np.uint64(1)) & np.uint64(0x5555555555555555)
    value = (value & np.uint64(0x3333333333333333)) + ((value >> np.uint64(2)) & np.uint64(0x3333333333333333))
    value = (value + (value >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (value * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=False)
def _accumulate(levels, masks, exclusive):
    n, m = levels.shape
    words = masks.shape[2]
    once = np.zeros(words, dtype=np.uint64)
    multiple = np.zeros(words, dtype=np.uint64)
    individual = np.empty((n if exclusive else 0, words), dtype=np.uint64)
    for i in range(n):
        for block in range(words):
            bits = masks[0, levels[i, 0], block]
            for j in range(1, m):
                bits &= masks[j, levels[i, j], block]
                if not bits:
                    break
            if exclusive:
                multiple[block] |= once[block] & bits
                individual[i, block] = bits
            once[block] |= bits
    total = 0
    for bits in once:
        total += _popcount(bits)
    counts = np.zeros(n if exclusive else 0)
    if exclusive:
        for i in range(n):
            for block in range(words):
                counts[i] += _popcount(individual[i, block] & ~multiple[block])
    return total, counts


@lru_cache
def _sample_masks(dimension, power, seed):
    samples = Sobol(dimension, scramble=True, seed=seed).random_base2(power)
    count = len(samples)
    # Each coordinate visits every dyadic stratum once. Bucket midpoints give
    # integer threshold lookup and allow 64 dominance samples per CPU word.
    buckets = np.floor(count * samples).astype(np.int32)
    masks = np.empty((dimension, count + 1, count // 64), dtype=np.uint64)
    cutoffs = np.arange(count + 1)[:, None]
    for j in range(dimension):
        masks[j] = np.packbits(buckets[:, j] >= cutoffs, axis=1).view(np.uint64)
    return masks


class SobolSearchHypervolume:
    def __init__(self, dimension, power=12, seed=19473):
        self.samples = 2**power
        self.masks = _sample_masks(dimension, power, seed)

    def _count(self, points, upper, lower, exclusive):
        if not len(points):
            return 0.0, np.zeros(0)
        lo = points.min(axis=0) if lower is None else lower
        width = upper - lo
        if np.any(width <= 0):
            return 0.0, np.zeros(len(points))
        levels = np.ceil(self.samples * ((points - lo) / width) - 0.5)
        levels = levels.clip(0, self.samples).astype(np.int32)
        count, counts = _accumulate(levels, self.masks, exclusive)
        volume_per_sample = np.prod(width) / self.samples
        return count * volume_per_sample, counts * volume_per_sample

    def value(self, points, upper, *, lower=None):
        return self._count(points, upper, lower, False)[0]

    def contributions(self, points, upper):
        return self._count(points, upper, None, True)[1]
