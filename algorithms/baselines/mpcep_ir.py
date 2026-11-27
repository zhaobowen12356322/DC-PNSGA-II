"""Independent reproduction (IR) of MPCEP following Xu, Xu, Wang, and Li (2026).

Publication DOI: 10.1016/j.swevo.2026.102534.

MPCEP-Online-IR uses evaluated solutions without access to the true Pareto
front. Every offspring and local trial counts against B. MPCEP-IR-PF is
the explicitly oracle-assisted sensitivity arm."""


from dataclasses import dataclass

import numpy as np
from pymoo.indicators.hv.exact import hv_exact, hvc_exact
from pymoo.operators.crossover.sbx import cross_sbx
from pymoo.operators.mutation.pm import mut_pm
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.special import expit, softmax
from scipy.stats import rankdata


ACTION_NAMES = ("global_exploration", "local_exploitation", "balance_guidance")


@dataclass(frozen=True)
class Settings:
    population: int = 150
    generations: int = 500
    learning_rate: float = 0.3
    discount: float = 0.9
    policy: str = "softmax"
    exploration: float = 0.9
    weights: tuple = (1 / 3, 1 / 3, 1 / 3)
    mutation_rates: tuple = (0.03, 0.01, 0.0003)
    mutation_multipliers: tuple = (0.5, 1.5)
    local_radii: tuple = (0.10, 0.02, 0.05)
    crossover_bounds: tuple = (0.6, 1.0)
    crossover_sensitivity: float = 1.0
    mutation_sensitivity: float = 1.0
    eta_c: float = 15.0
    eta_m: float = 20.0
    convergence_threshold: float = 0.001
    preference_threshold: float = 0.0
    diversity_threshold: float = 0.05
    stall_threshold: float = 0.001
    similarity_epsilon: float = 1e-12
    size_step: int = 5
    minimum_size: int | None = None

    def __post_init__(self):
        if self.minimum_size is None:
            object.__setattr__(self, "minimum_size", max(2, self.population // 5))
        for value in (self.population, self.generations, self.size_step, self.minimum_size):
            if not isinstance(value, (int, np.integer)):
                raise ValueError("Population, generations, size step and minimum size must be integers")
        if self.minimum_size < 1 or self.population < 3 * self.minimum_size:
            raise ValueError("Population must hold all three minimum-size subpopulations")
        if self.generations < 0 or self.size_step < 1:
            raise ValueError("Require non-negative generations and a positive size step")
        if self.policy not in ("softmax", "epsilon_greedy"):
            raise ValueError("Unknown MPCEP action policy")
        if not all(0 <= p <= 1 for p in (self.learning_rate, self.discount, self.exploration)):
            raise ValueError("Q-learning settings must lie in [0, 1]")
        if len(self.weights) != 3 or min(self.weights) < 0 or not np.isclose(sum(self.weights), 1):
            raise ValueError("Weights must be three nonnegative indicator weights summing to one")
        if len(self.mutation_rates) != 3 or len(self.local_radii) != 3:
            raise ValueError("Each of the three actions needs a mutation rate and local radius")
        lo, hi = self.mutation_multipliers
        if not (0 <= lo <= hi and all(0 < p * hi <= 1 for p in self.mutation_rates)):
            raise ValueError("Action-specific mutation probability bounds must lie in [0, 1]")
        c_min, c_max = self.crossover_bounds
        if not (0 <= c_min <= c_max <= 1 and all(0 < r <= 1 for r in self.local_radii)):
            raise ValueError("Crossover probability bounds and local radii must lie in [0, 1]")
        numeric = (self.convergence_threshold, self.diversity_threshold, self.stall_threshold,
                   self.eta_c, self.eta_m, self.crossover_sensitivity, self.mutation_sensitivity)
        if not (all(np.isfinite(x) and x >= 0 for x in numeric)
                and np.isfinite(self.preference_threshold)
                and np.isfinite(self.similarity_epsilon) and self.similarity_epsilon > 0):
            raise ValueError("Invalid operator parameters or state thresholds")


@dataclass
class Indicators:
    convergence: np.ndarray
    diversity: np.ndarray
    historical: np.ndarray
    reverse_similarity: np.ndarray
    preference: np.ndarray


def indicators(F, reference_tree, history, settings):
    """Individual indicators from Eqs. (2)–(8), in objective units."""
    distances = cdist(F, F)
    diversity = distances.sum(axis=1) / max(1, len(F) - 1)
    convergence = reference_tree.query(F)[0]
    historical = np.zeros(len(F))
    reverse_similarity = np.zeros(len(F))
    if len(history):
        history_dist = cdist(F, history)
        historical = history_dist.mean(axis=1)
        reverse_similarity = (1 / (history_dist + settings.similarity_epsilon)).sum(axis=1)
    pd, pc, ph = settings.weights
    preference = pd * diversity - pc * convergence + ph * historical
    return Indicators(convergence, diversity, historical, reverse_similarity, preference)


def population_state(scores, sizes):
    """Cols 0–2 form the state in Eqs. (12)–(13); cols 3–4 are diagnostics."""
    arr = np.column_stack((scores.convergence, scores.diversity, scores.historical,
                           scores.preference, scores.reverse_similarity))
    return np.asarray([group.mean(axis=0) for group in np.split(arr, np.cumsum(sizes)[:-1])])


def adjust_sizes(sizes, state, previous, settings):
    """Evaluate Eqs. (14)–(17), (21) and transfer seats as in Algorithm 3."""
    converged = np.zeros(3, dtype=bool)
    use_rl_for_preference = False
    if previous is not None:
        converged = np.abs(state[:, 0] - previous[:, 0]) < settings.convergence_threshold
        use_rl_for_preference = bool(abs(state[2, 3] - previous[2, 3]) < settings.stall_threshold)
    underperforming = state[:, 3] < settings.preference_threshold
    low_diversity = state[:, 1] < settings.diversity_threshold
    exploring = ~low_diversity & (state[:, 0] > settings.convergence_threshold)
    priority = (underperforming.astype(int) + low_diversity + exploring - converged)
    priority += [not converged[0] and state[0, 0] > np.median(state[:, 0]),
                 low_diversity[1], use_rl_for_preference]
    updated = sizes.copy()
    receiver = np.lexsort((sizes, -priority))[0]
    donors = np.flatnonzero((priority < priority[receiver]) & (sizes > settings.minimum_size))
    if len(donors):
        donor = donors[np.lexsort((-sizes[donors], priority[donors]))[0]]
        transfer = min(settings.size_step, sizes[donor] - settings.minimum_size)
        updated[receiver] += transfer
        updated[donor] -= transfer
    return updated, use_rl_for_preference


class QController:
    def __init__(self, state, settings):
        # Fixed bins make the nine continuous components usable in a tabular controller.
        self.scale = np.maximum(np.max(np.abs(state[:, :3]), axis=0), 1e-12)
        self.scale[2] = self.scale[1]  # history is empty at initialization
        self.table = {}
        self.settings = settings

    def key(self, state):
        return tuple(np.digitize((state[:, :3] / self.scale).ravel(), [0.25, 0.75, 1.25, 2.0]))

    def select(self, key, rng):
        q = self.table.setdefault(key, np.zeros(len(ACTION_NAMES)))
        if self.settings.policy == "softmax":
            return int(rng.choice(len(q), p=softmax(q)))
        if rng.random() < self.settings.exploration:
            return int(rng.integers(len(q)))
        return int(rng.choice(np.flatnonzero(q == q.max())))

    def update(self, key, action, reward, next_key, terminal):
        q = self.table[key]
        future = 0.0 if terminal else self.table.setdefault(next_key, np.zeros(len(ACTION_NAMES))).max()
        q[action] += self.settings.learning_rate * (reward + self.settings.discount * future - q[action])


def variation_rates(action, q, settings):
    """Sigmoid maps for crossover and mutation in Eqs. (19)–(20)."""
    c_min, c_max = settings.crossover_bounds
    m_min, m_max = np.array(settings.mutation_multipliers) * settings.mutation_rates[action]
    cross = c_min + (c_max - c_min) * expit(settings.crossover_sensitivity * q)
    mutation = m_max - (m_max - m_min) * expit(settings.mutation_sensitivity * q)
    return float(cross), float(mutation)


def nondominated_indices(F):
    _, unique = np.unique(F, axis=0, return_index=True)
    unique.sort()
    return unique[NonDominatedSorting().do(F[unique], only_non_dominated_front=True)]


def hv_contributions(F, hv_ref):
    contribution = np.zeros(len(F))
    inside = np.all(F < hv_ref, axis=1)
    if inside.any():
        contribution[inside] = hvc_exact(hv_ref, F[inside])
    return contribution


def role_orderings(F, scores, reference, hv_ref, contributions=hv_contributions):
    """Pareto rank first, then GD, diversity/IGD or a preference/HV ensemble."""
    _, rank = NonDominatedSorting().do(F, return_rank=True)
    dist, closest = cKDTree(F).query(reference, k=2)
    igd_contribution = np.bincount(closest[:, 0], weights=dist[:, 1] - dist[:, 0],
                                   minlength=len(F)) / len(reference)
    hv_contribution = np.zeros(len(F))
    front = rank == 0
    hv_contribution[front] = contributions(F[front], hv_ref)
    # Ordinal aggregation avoids combining the units of Pref and HV directly.
    ensemble = rankdata(-scores.preference) + rankdata(-hv_contribution)
    return np.asarray([
        np.lexsort((-scores.preference, scores.convergence, rank)),
        np.lexsort((-scores.diversity, -igd_contribution, rank)),
        np.lexsort((-scores.preference, ensemble, rank)),
    ])


def select_by_role(orders, sizes):
    """Fill the three role quotas from a shared ranked pool without reusing rows."""
    selected = [[], [], []]
    used = np.zeros(orders.shape[1], dtype=bool)
    offsets = np.zeros(3, dtype=int)
    for i in range(max(sizes)):
        for role in np.flatnonzero(sizes > i):
            order = orders[role]
            while used[order[offsets[role]]]:
                offsets[role] += 1
            index = order[offsets[role]]
            used[index] = True
            selected[role].append(index)
    return np.concatenate(selected)


def update_archive(archive_X, archive_F, X, F, size, hv_ref, contributions=hv_contributions):
    all_X, all_F = np.vstack((archive_X, X)), np.vstack((archive_F, F))
    front = nondominated_indices(all_F)
    if len(front) > 2 * size:
        objectives = all_F[front]
        contrib = contributions(objectives, hv_ref)
        spread = cdist(objectives, objectives).sum(axis=1)
        front = front[np.lexsort((-spread, -contrib))[:size]]
    return all_X[front], all_F[front]


def offspring(X, ranks, count, cross, mutation, lower, upper, binary, rng, settings):
    pair = rng.integers(len(X), size=(count, 2, 2))
    winner = np.argmin(ranks[pair], axis=2)
    parents = X[np.take_along_axis(pair, winner[..., None], axis=2)[..., 0]]
    children = parents[:, 0].copy()
    crossed = np.flatnonzero(rng.random(count) < cross)
    if binary:
        choose_second = rng.random((len(crossed), X.shape[1])) < 0.5
        children[crossed] = np.where(choose_second, parents[crossed, 1], children[crossed])
        flip = rng.random(children.shape) < mutation
        return np.where(flip, 1 - children, children)
    if len(crossed):
        shape = (len(crossed), 1)
        pairs = cross_sbx(
            parents[crossed].swapaxes(0, 1), lower, upper,
            np.full(shape, settings.eta_c), np.full(shape, 0.5), np.full(shape, 0.5),
            random_state=rng,
        )
        children[crossed] = pairs[rng.integers(2, size=len(crossed)), np.arange(len(crossed))]
    return mut_pm(children, lower, upper, np.full(count, settings.eta_m),
                  np.full(count, mutation), at_least_once=False, random_state=rng)


def refine(X, F, radii, lower, upper, binary, evaluate, rng):
    """Evaluate one local proposal per row and retain only Pareto improvements."""
    neighbor = X.copy()
    rows = np.arange(len(X))
    cols = rng.choice(np.flatnonzero(upper > lower), size=len(X))
    if binary:
        neighbor[rows, cols] = 1 - neighbor[rows, cols]
    else:
        neighbor[rows, cols] += rng.uniform(-1.0, 1.0, len(X)) * radii * (upper - lower)[cols]
        np.clip(neighbor, lower, upper, out=neighbor)
    neighbor_F = evaluate(neighbor)
    improves = np.all(neighbor_F <= F, axis=1) & np.any(neighbor_F < F, axis=1)
    X[improves], F[improves] = neighbor[improves], neighbor_F[improves]
    return int(improves.sum())


def reproduce(problem, search_reference, seed, settings=Settings(), *,
              max_evaluations=None, initial_X=None, initial_F=None, binary=False,
              hv_backend=None):
    """Run on a bounded, unconstrained pymoo problem.

    A fixed reference implements Eq. (5). None selects the online adaptation,
    using the historical archive at the start of each generation.

    Pre-evaluated initial_F, when supplied with initial_X, consumes len(initial_X)
    of the total FE budget. The caller is responsible for its provenance.
    """
    n = settings.population
    lower, upper = np.asarray(problem.xl, dtype=float), np.asarray(problem.xu, dtype=float)
    if problem.has_constraints() or problem.n_obj < 2:
        raise ValueError("MPCEP requires an unconstrained multiobjective problem")
    if (lower.shape != (problem.n_var,) or upper.shape != lower.shape
            or not np.isfinite([lower, upper]).all() or np.any(lower > upper)
            or not np.any(upper > lower)):
        raise ValueError("Finite decision bounds with at least one free variable are required")
    if binary and not (np.all(lower == 0) and np.all(upper == 1)):
        raise ValueError("Binary MPCEP requires [0, 1] bounds for every variable")
    online = search_reference is None
    if not online:
        reference = np.asarray(search_reference, dtype=float)
        if (reference.ndim != 2 or reference.shape[1] != problem.n_obj
                or len(reference) == 0 or not np.isfinite(reference).all()):
            raise ValueError("Supply a nonempty, finite search reference for Eq. (5)")
    if max_evaluations is not None and (int(max_evaluations) != max_evaluations or max_evaluations < n):
        raise ValueError("FE budget must be an integer covering initial population")
    budget = n + 2 * n * settings.generations if max_evaluations is None else int(max_evaluations)
    rng = np.random.default_rng(seed)
    n_eval = 0

    def evaluate(decisions):
        nonlocal n_eval
        if n_eval + len(decisions) > budget:
            raise RuntimeError("MPCEP would exceed the evaluation budget")
        output = problem.evaluate(decisions.astype(bool) if binary else decisions,
                                  return_values_of=["F"])
        n_eval += len(decisions)
        output = np.asarray(output, dtype=float)
        if output.shape != (len(decisions), problem.n_obj) or not np.isfinite(output).all():
            raise ValueError("Invalid objective matrix returned by the problem")
        return output

    if initial_X is None:
        if initial_F is not None:
            raise ValueError("initial_F requires matching initial_X")
        X = rng.integers(2, size=(n, problem.n_var)).astype(float) if binary else rng.uniform(
            lower, upper, size=(n, problem.n_var))
    else:
        X = np.asarray(initial_X, dtype=float).copy()
        if (X.shape != (n, problem.n_var) or not np.isfinite(X).all()
                or np.any(X < lower) or np.any(X > upper) or (binary and np.any(X != np.round(X)))):
            raise ValueError("Invalid initial decision matrix")
    if initial_F is None:
        F = evaluate(X)
    else:
        F = np.asarray(initial_F, dtype=float).copy()
        if F.shape != (n, problem.n_obj) or not np.isfinite(F).all():
            raise ValueError("Invalid initial objective matrix")
        n_eval = n

    sizes = np.full(3, n // 3, dtype=int)
    sizes[:n % 3] += 1
    initial_sizes = sizes.copy()
    start_X, start_F = X.copy(), F.copy()
    archive_indices = nondominated_indices(F)
    archive_X, archive_F = X[archive_indices], F[archive_indices]
    if online:
        reference = archive_F
    reference_tree = cKDTree(reference)
    joint = np.vstack((reference, F))
    hv_ref = joint.max(axis=0) + 0.1 * np.maximum(np.ptp(joint, axis=0), 1e-12)
    contributions = hv_contributions if hv_backend is None else hv_backend.contributions
    history = []
    parent_scores = indicators(F, reference_tree, history, settings)
    state = population_state(parent_scores, sizes)
    controller = QController(state, settings)
    previous = None
    trace = []

    def quality(objectives, lower=None):
        igd = cKDTree(objectives).query(reference)[0].mean()
        volume = (hv_exact(hv_ref, objectives) if hv_backend is None
                  else hv_backend.value(objectives, hv_ref, lower=lower))
        return np.array([igd, volume])

    old_quality = initial_quality = quality(F)
    for generation in range(1, settings.generations + 1):
        remaining = budget - n_eval
        if remaining == 0:
            break
        if online and generation > 1:
            reference = archive_F
            reference_tree = cKDTree(reference)
            parent_scores = indicators(F, reference_tree, history, settings)
            state = population_state(parent_scores, sizes)
            previous = population_state(
                indicators(previous_F, reference_tree, history[:-1], settings), previous_sizes)
        next_sizes, use_rl = adjust_sizes(sizes, state, previous, settings)
        key = controller.key(state)
        action = controller.select(key, rng)
        q = float(controller.table[key][action])
        action_ids = np.array([action, action, action if use_rl else 2])
        rates = [variation_rates(a, q if k != 2 or use_rl else 0.0, settings)
                 for k, a in enumerate(action_ids)]

        count = min(n, (remaining + 1) // 2)
        desired = count * next_sizes / n
        allocation = desired.astype(int)
        leftover = count - int(allocation.sum())
        allocation[np.argsort(-(desired - allocation), kind="stable")[:leftover]] += 1
        orders = role_orderings(F, parent_scores, reference, hv_ref, contributions)
        ranks = np.argsort(orders, axis=1)
        ends = np.r_[0, np.cumsum(sizes)]
        batches = []
        for role, num in enumerate(allocation):
            if num:
                group = slice(ends[role], ends[role + 1])
                batches.append(offspring(X[group], ranks[role, group], num, *rates[role],
                                          lower, upper, binary, rng, settings))
        child_X = np.concatenate(batches)
        child_F = evaluate(child_X)
        local_count = min(count, budget - n_eval)
        accepted = 0
        if local_count:
            local = rng.permutation(count)[:local_count]
            radii = np.repeat(np.array(settings.local_radii)[action_ids], allocation)
            probe_X, probe_F = child_X[local], child_F[local]
            accepted = refine(probe_X, probe_F, radii[local], lower, upper, binary, evaluate, rng)
            child_X[local], child_F[local] = probe_X, probe_F

        pool_X, pool_F = np.vstack((X, child_X)), np.vstack((F, child_F))
        archive_X, archive_F = update_archive(archive_X, archive_F, pool_X, pool_F, n, hv_ref, contributions)
        present = {tuple(row) for row in pool_X}
        extra = np.array([tuple(row) not in present for row in archive_X])
        pool_X = np.vstack((pool_X, archive_X[extra]))
        pool_F = np.vstack((pool_F, archive_F[extra]))
        pool_scores = indicators(pool_F, reference_tree, history, settings)
        indices = select_by_role(role_orderings(pool_F, pool_scores, reference, hv_ref, contributions), next_sizes)
        history.append(F[np.argmax(parent_scores.preference)].copy())
        previous_F, previous_sizes = F, sizes
        X, F, sizes = pool_X[indices], pool_F[indices], next_sizes
        parent_scores = indicators(F, reference_tree, history, settings)
        new_state = population_state(parent_scores, sizes)
        hv_lower = None
        if online or hv_backend is not None:
            if hv_backend is not None:
                hv_lower = np.minimum(previous_F.min(axis=0), F.min(axis=0))
            old_quality = quality(previous_F, hv_lower)
        new_quality = quality(F, hv_lower)
        increments = (new_quality - old_quality) / np.maximum(np.maximum(old_quality, new_quality), 1e-12)
        increments[0] *= -1  # IGD should decrease, HV should increase.
        reward = float(increments.mean())
        terminal = generation == settings.generations or n_eval == budget
        controller.update(key, action, reward, controller.key(new_state), terminal)
        trace.append(dict(generation=generation, evaluations=n_eval, sizes=sizes.tolist(),
                          offspring=allocation.tolist(), local_evaluations=local_count,
                          accepted_local=accepted, action=ACTION_NAMES[action],
                          preference_rl_active=use_rl, crossover=[p[0] for p in rates],
                          mutation=[p[1] for p in rates], reward=reward,
                          reward_gains=np.maximum(increments, 0).mean().item(),
                          reward_penalties=-np.minimum(increments, 0).mean().item(),
                          q_before=q, q_after=float(controller.table[key][action]),
                          search_reference_size=len(reference),
                          igd=float(new_quality[0]), hv=float(new_quality[1]), archive_size=len(archive_F),
                          mean_reverse_similarity=new_state[:, 4].tolist()))
        previous, state = state, new_state
        old_quality = new_quality

    nd = nondominated_indices(F)
    return dict(X=X[nd], F=F[nd], population_X=X, population_F=F, archive_X=archive_X,
                archive_F=archive_F, initial_X=start_X, initial_F=start_F, sizes=sizes,
                initial_sizes=initial_sizes, n_eval=n_eval, trace=trace, hv_reference=hv_ref,
                initial_igd=float(initial_quality[0]), initial_hv=float(initial_quality[1]),
                final_igd=float(old_quality[0]), final_hv=float(old_quality[1]))
