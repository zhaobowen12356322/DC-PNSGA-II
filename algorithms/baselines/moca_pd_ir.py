"""Independent reproduction (IR) of MOCA-PD following Zhou, Du, and Arai (2023).

Publication DOI: 10.1016/j.swevo.2023.101349.

The benchmark adapter shares the paired initial population, counts every
objective evaluation against B, and applies the common output cap."""

from dataclasses import dataclass, asdict
import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting


@dataclass(frozen=True)
class Settings:
    population: int = 100
    leaders: int = 20
    rho: float = 1e-6
    eta_c: float = 15.
    eta_m: float = 20.
    teamwork1_probability: float = .5
    sbx_probability: float = .8
    # p.3 literally says 'large Pr', although Eq.6 says smaller is preferred.
    supplement: str = 'large_pr_literal'
    # Algorithm 1 line22 sets ND before line23 truncates M.
    carry_nd: str = 'before_archive_filter'


def nondominated(F):
    if not len(F):
        return np.array([], dtype=int)
    # Identical objective vectors do not constitute distinct elite phenotypes.
    _, first = np.unique(F, axis=0, return_index=True)
    first.sort()
    return first[NonDominatedSorting().do(F[first], only_non_dominated_front=True)]


def chebyshev(F, aspiration, reservation, rho=1e-6):
    gap = np.asarray(reservation) - np.asarray(aspiration)
    if np.any(gap <= 0):
        raise ValueError('Every reservation component must exceed aspiration')
    D = np.asarray(F) - aspiration
    return np.max(D / gap, axis=1) + rho * D.sum(axis=1)


def select_groups(X, F, aspiration, reservation, cfg, nd=None):
    center = int(np.argmin(chebyshev(F, aspiration, reservation, cfg.rho)))
    pr = np.max(np.abs(F - F[center]), axis=1)
    if nd is None:
        nd = nondominated(F)
    ranked = nd[np.argsort(pr[nd], kind='stable')]
    elite = ranked[:cfg.leaders]
    common = ranked[cfg.leaders:]
    if len(elite) < cfg.leaders:
        dominated = np.setdiff1d(np.arange(len(F)), nd)
        sign = -1 if cfg.supplement == 'large_pr_literal' else 1
        supplements = dominated[np.argsort(sign * pr[dominated], kind='stable')]
        elite = np.r_[elite, supplements[:cfg.leaders-len(elite)]]
    if not len(elite):
        raise RuntimeError('Empty leader pool')
    return elite, common, F[center].copy(), pr[elite]


def team_sizes(pr, population):
    """Eq.7 floor quotas; exclude singular center, then give it 2*max quota.

    Paper does not specify the denominator at Pr=0 or rounding remainder.
    Positive quotas are not re-normalized after the prescribed center boost.
    """
    pr = np.asarray(pr, float)
    positive = pr > 1e-14
    sizes = np.zeros(len(pr), dtype=int)
    if positive.any():
        inv = 1. / pr[positive]
        sizes[positive] = np.floor(population * inv / inv.sum()).astype(int)
        sizes[~positive] = 2 * max(1, int(sizes[positive].max()))
    else:
        # Undefined all-zero case: deterministic balanced nonempty teams.
        sizes[:] = population // len(pr)
        sizes[:population % len(pr)] += 1
    if not sizes.any():
        sizes[0] = population
    return sizes


def epsilon_archive(X, F, center, epsilon, veto, *, already_nondominated=False):
    """Section3.4: Pareto filter, epsilon cells, strict veto box (Eq.8).

    Fig.3's B is the physical lower-left cell corner: epsilon*floor(F/epsilon).
    It is not the dimensionless cell index used as a point in objective units.
    """
    if not already_nondominated:
        ids = nondominated(F)
        X, F = X[ids], F[ids]
    if not len(F):
        return X, F
    boxes = np.floor(F / epsilon).astype(np.int64)
    distances = np.linalg.norm(F - boxes * epsilon, axis=1)
    order = np.argsort(distances, kind='stable')
    _, first = np.unique(boxes[order], axis=0, return_index=True)
    keep = np.sort(order[first])
    keep = keep[np.all(np.abs(F[keep] - center) < veto, axis=1)]
    return X[keep], F[keep]


def sbx(x, y, rng, eta):
    u = rng.random(x.shape)
    beta = np.where(u <= .5, (2*u)**(1/(eta+1)),
                    (2*np.maximum(1-u, 1e-15))**(-1/(eta+1)))
    sign = np.where(rng.random(x.shape) >= .5, 1., -1.)
    return .5 * (x+y) + .5 * sign * beta * (x-y)


def rco(x, y, rng):
    z = np.empty_like(x)
    n = x.shape[1]
    # Eq.14 requires 1<s1<s2<n, using 1-based indices.
    for i in range(len(x)):
        a, b = np.sort(rng.choice(np.arange(1, n-1), 2, replace=False))
        parent, donor = (x[i], y[i]) if rng.random() >= .5 else (y[i], x[i])
        z[i] = parent
        z[i, a:b+1] = donor[a:b+1][::-1]
    return z


def mutate(X, xl, xu, rng, eta):
    X = np.clip(X, xl, xu)
    span = xu-xl
    d1 = (X-xl)/span
    d2 = (xu-X)/span
    u = rng.random(X.shape)
    power = 1/(eta+1)
    delta = np.where(u <= .5,
        (2*u + (1-2*u)*(1-d1)**(eta+1))**power-1,
        1-(2*(1-u)+2*(u-.5)*(1-d2)**(eta+1))**power)
    mask = rng.random(X.shape) < 1/X.shape[1]
    return np.clip(X + np.where(mask, delta*span, 0.), xl, xu)


def reproduce(problem, initial_X, initial_F, seed, aspiration, reservation,
              epsilon, veto, coordinate_origin=None, coordinate_scale=None,
              cfg=None, *, pareto_union=None):
    cfg = cfg or Settings()
    rng = np.random.default_rng(seed)
    origin = np.zeros(problem.n_obj) if coordinate_origin is None else np.asarray(coordinate_origin, float)
    scale = np.ones(problem.n_obj) if coordinate_scale is None else np.asarray(coordinate_scale, float)
    if np.any(scale <= 0):
        raise ValueError('Positive fixed public coordinate units required')
    X = np.asarray(initial_X, float).copy()
    F = (np.asarray(initial_F, float)-origin)/scale
    nd = nondominated(F)
    MX, MF = X[nd].copy(), F[nd].copy()
    working_nd = nd if pareto_union is not None else None
    traces = []
    history = []
    counts = dict(teamwork_I_SBX=0, teamwork_I_RCO=0, teamwork_II_SCO=0,
                  teamwork_II_copy=0, elite_supplement_generations=0,
                  empty_archive_generations=0, shortened_generations=0)
    generation = 0
    def snapshot(center):
        traces.append(dict(generation=generation, evaluations=problem.actual_evaluations,
            archive_size=len(MF), working_size=len(F), center=center.tolist(),
            best_chebyshev=float(chebyshev(F, aspiration, reservation, cfg.rho).min())))
        history.append(MF*scale+origin)
    first_center = F[int(np.argmin(chebyshev(F, aspiration, reservation, cfg.rho)))]
    snapshot(first_center)
    while problem.remaining:
        generation += 1
        elite, common, center, pr = select_groups(X, F, aspiration, reservation, cfg, working_nd)
        if (len(nondominated(F)) if working_nd is None else len(working_nd)) < cfg.leaders:
            counts['elite_supplement_generations'] += 1
        sizes = team_sizes(pr, cfg.population)
        owner = np.repeat(np.arange(len(elite)), sizes)
        # Randomize final partial generation so early leader indices get no advantage.
        if len(owner) > problem.remaining:
            counts['shortened_generations'] += 1
            owner = rng.permutation(owner)[:problem.remaining]
        A = X[elite[owner]]
        children = A.copy()
        I = rng.random(len(A)) < cfg.teamwork1_probability
        if len(elite) == 1:
            I[:] = False
        if I.any():
            chosen = rng.integers(0, len(elite)-1, I.sum())
            chosen += chosen >= owner[I]
            B = X[elite[chosen]]
            use_sbx = rng.random(I.sum()) < cfg.sbx_probability
            tmp = A[I].copy()
            tmp[use_sbx] = sbx(A[I][use_sbx], B[use_sbx], rng, cfg.eta_c)
            tmp[~use_sbx] = rco(A[I][~use_sbx], B[~use_sbx], rng)
            children[I] = tmp
            counts['teamwork_I_SBX'] += int(use_sbx.sum())
            counts['teamwork_I_RCO'] += int((~use_sbx).sum())
        if (~I).any():
            if len(common):
                B = X[rng.choice(common, (~I).sum())]
                children[~I] = A[~I] + rng.uniform(-1,1,B.shape)*(A[~I]-B)
                counts['teamwork_II_SCO'] += int((~I).sum())
            else:
                counts['teamwork_II_copy'] += int((~I).sum())
        children = mutate(children, problem.xl, problem.xu, rng, cfg.eta_m)
        problem.phase = 'MOCA-PD_team_offspring'
        child_F = (problem.evaluate(children)-origin)/scale
        nd = nondominated(child_F)
        dominated = np.setdiff1d(np.arange(len(child_F)), nd)
        union_X = np.vstack([children[nd], MX])
        union_F = np.vstack([child_F[nd], MF])
        union_nd = (nondominated(union_F) if pareto_union is None
                    else pareto_union(child_F[nd], MF))
        NX, NF = union_X[union_nd], union_F[union_nd]
        # Algorithm1 line23 uses the middle point from this generation (line5).
        MX, MF = epsilon_archive(NX, NF, center, np.asarray(epsilon), np.asarray(veto),
                                 already_nondominated=pareto_union is not None)
        counts['empty_archive_generations'] += int(not len(MF))
        if cfg.carry_nd == 'before_archive_filter':
            X = np.vstack([NX, children[dominated]])
            F = np.vstack([NF, child_F[dominated]])
        else:
            X = np.vstack([MX, children[dominated]])
            F = np.vstack([MF, child_F[dominated]])
        # Undefined empty continuation: retain offspring, never use evaluation truth.
        if not len(F):
            X, F = children, child_F
        if pareto_union is not None:
            working_nd = (np.arange(len(NF)) if cfg.carry_nd == 'before_archive_filter'
                          and len(NF) else nondominated(F))
        if generation % 20 == 0 or not problem.remaining:
            snapshot(center)
    return dict(X=MX, F=MF*scale+origin, population_X=X, population_F=F*scale+origin,
        initial_X=initial_X, initial_F=initial_F, trace=traces, history=history,
        n_eval=problem.actual_evaluations, diagnostics=counts,
        settings=asdict(cfg), coordinate_origin=origin, coordinate_scale=scale)


def cap_output(X, F, limit=100, origin=None, scale=None):
    """Deterministic max-min objective spread, no PF/evaluation-ROI access.

    Start with normalized-objective lexicographic minimum; then maximize nearest
    selected distance. Ties use the same lexicographic order. Native output saved.
    """
    if len(F) <= limit:
        return X.copy(), F.copy()
    U = (F-(0 if origin is None else origin))/(1 if scale is None else scale)
    order = np.lexsort(tuple(U[:, j] for j in reversed(range(U.shape[1]))))
    A = U[order]
    ids = [0]
    distances = np.sum((A-A[0])**2, axis=1)
    distances[0] = -np.inf
    while len(ids) < limit:
        k = int(np.argmax(distances))
        ids.append(k)
        distances = np.minimum(distances, np.sum((A-A[k])**2, axis=1))
        distances[ids] = -np.inf
    ids = order[np.asarray(ids)]
    return X[ids].copy(), F[ids].copy()
