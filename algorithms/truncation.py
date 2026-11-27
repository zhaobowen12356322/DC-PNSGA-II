"""Fixed preference-target sequences for DC-PNSGA-II."""

from heapq import heappop, heappush

import numpy as np


def _interior_anchor(start, spread):
    """Maximize the minimum scaled slack along the ray to the barycenter."""
    delta = 1.0 / len(start) - start
    scaled_delta = delta / spread
    radius = np.linalg.norm(scaled_delta)
    lo, hi = 0.0, 1.0 / max(1.0, radius)
    slopes = np.r_[-radius, scaled_delta]
    intercepts = np.r_[1.0, start / spread]
    # The minimum of the affine slacks is concave. Bisect on a slope
    # of the active constraint to find a maximizer on the feasible segment.
    for _ in range(40):
        mid = (lo + hi) / 2
        active = int(np.argmin(intercepts + mid * slopes))
        if slopes[active] > 0:
            lo = mid
        else:
            hi = mid
    return start + ((lo + hi) / 2) * delta


def hit_and_run(center, spread, count, *, steps=100, seed=0):
    """Return feasible chain endpoints using uniform draws along clipped chords."""
    center = np.asarray(center, dtype=float)
    spread = np.asarray(spread, dtype=float)
    if (center.ndim != 1 or len(center) < 2 or center.shape != spread.shape
            or not np.isfinite(center).all() or not np.isfinite(spread).all()
            or np.any(center < 0) or np.any(spread <= 0)
            or abs(center.sum() - 1.0) > 1.0e-8 or count < 1 or steps < 1):
        raise ValueError("Expected simplex center, positive spreads, and positive counts.")

    start = center / center.sum()
    if np.any(start != start[0]):
        start = _interior_anchor(start, spread)
    x = np.broadcast_to(start, (count, len(start))).copy()
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        direction = rng.standard_normal(x.shape)
        direction -= direction.mean(axis=1, keepdims=True)
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)

        crossings = np.divide(-x, direction, out=np.zeros_like(x), where=direction != 0)
        lo = np.max(crossings, axis=1, where=direction > 0, initial=-np.inf)
        hi = np.min(crossings, axis=1, where=direction < 0, initial=np.inf)
        r = (x - center) / spread
        d = direction / spread
        a = np.einsum("ij,ij->i", d, d)
        b = np.einsum("ij,ij->i", r, d)
        c = np.minimum(np.einsum("ij,ij->i", r, r) - 1.0, 0.0)
        root = np.sqrt(b * b - a * c)

        # Compute the root nearest zero through the product of the roots.
        # This avoids cancellation for a point already near the ellipsoid.
        far = -b - np.copysign(root, b)
        far_root = far / a
        near_root = np.divide(c, far, out=np.zeros_like(c), where=far != 0)
        lo = np.maximum(lo, np.minimum(far_root, near_root))
        hi = np.minimum(hi, np.maximum(far_root, near_root))
        t = lo + rng.random(count) * (hi - lo)
        x += t[:, None] * direction
        np.maximum(x, 0.0, out=x)

    x /= x.sum(axis=1, keepdims=True)
    if (not np.isfinite(x).all()
            or np.any(np.sum(((x - center) / spread) ** 2, axis=1) > 1.0 + 1.0e-10)):
        raise ArithmeticError("Hit-and-Run lost ellipsoid feasibility.")
    return x


def _grid_candidates(center, spread, limit):
    partitions = 160
    i, j = np.triu_indices(partitions + 1)
    grid = np.column_stack((i, j - i, partitions - j)) / partitions
    inside = grid[np.sum(((grid - center) / spread) ** 2, axis=1) <= 1.0]
    if len(inside) <= limit:
        return inside
    spacing = np.linspace(0, len(inside) - 1, limit).round().astype(int)
    return inside[spacing]


def preference_target_prefix(center, spread, capacity):
    """Build an ordered max-min sequence from one pool shared by all prefixes."""
    center = np.asarray(center, dtype=float)
    spread = np.asarray(spread, dtype=float)
    count = max(2000, capacity)
    if capacity <= 0:
        return np.empty((0, len(center)))
    if len(center) == 3:
        pool = _grid_candidates(center, spread, count)
        if len(pool) < capacity:
            # A narrow ellipsoid can fall between all fixed-grid points.
            sampled = hit_and_run(center, spread, count - len(pool))
            pool = np.vstack((pool, sampled))
    else:
        pool = hit_and_run(center, spread, count)

    standardized = (pool - center) / spread
    index = int(np.argmin(np.einsum("ij,ij->i", standardized, standardized)))
    chosen = np.empty(capacity, dtype=int)
    distance = np.full(len(pool), np.inf)
    for k in range(capacity):
        chosen[k] = index
        delta = standardized - standardized[index]
        distance = np.minimum(distance, np.einsum("ij,ij->i", delta, delta))
        distance[index] = -np.inf
        index = int(np.argmax(distance))
    prefix = pool[chosen]
    prefix.setflags(write=False)
    return prefix


def weighted_asf_assign(normalized, targets, need):
    """Greedy columnwise assignment with stable candidate-order tie breaking."""
    take = min(need, len(normalized))
    if take == 0:
        return np.empty(0, dtype=int)
    weights = np.maximum(targets[:take], 1.0e-8)
    cost = np.max(normalized[:, None, :] / weights[None, :, :], axis=2)
    available = np.ones(len(normalized), dtype=bool)
    selected = np.empty(take, dtype=int)
    for i in range(len(weights)):
        index = int(np.argmin(cost[:, i]))
        if not available[index]:
            index = int(np.flatnonzero(available)[0])
        selected[i] = index
        cost[index] = np.inf
        available[index] = False
    remaining = take - len(weights)
    if remaining:
        candidates = np.flatnonzero(available)
        order = np.argsort(normalized[candidates].sum(axis=1), kind="stable")
        selected[len(weights):] = candidates[order[:remaining]]
    return selected


def truncate_rectangles(F, ordered, need):
    """Remove smallest interior contributions, updating only adjacent points."""
    if len(ordered) <= need:
        return ordered
    if need == 1:
        return ordered[-1:]
    x, y = F[ordered].T
    n = len(ordered)
    left = np.arange(-1, n - 1)
    right = np.arange(1, n + 1)
    alive = np.ones(n, dtype=bool)
    revisions = np.zeros(n, dtype=int)
    heap = []

    def update(i):
        if i == 0 or i == n - 1:
            return
        cost = max(x[right[i]] - x[i], 0.0) * max(y[left[i]] - y[i], 0.0)
        revisions[i] += 1
        heappush(heap, (cost, i, revisions[i]))

    for i in range(1, n - 1):
        update(i)
    remaining = n - need
    while remaining:
        _, i, revision = heappop(heap)
        if not alive[i] or revision != revisions[i]:
            continue
        a, b = left[i], right[i]
        right[a], left[b] = b, a
        alive[i] = False
        update(a)
        update(b)
        remaining -= 1
    return ordered[alive]
