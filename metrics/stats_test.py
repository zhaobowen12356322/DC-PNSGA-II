"""Paired Wilcoxon tests, step-down Holm adjustment, and joint IGD+ ranks."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import PermutationMethod, rankdata, wilcoxon


METRICS = ("ROI_HV", "ROI_IGD_plus", "ROI_Spacing",
           "Global_HV", "Global_IGD_plus", "R_HV", "R_IGD")
LOWER_IS_BETTER = {"ROI_IGD_plus", "Global_IGD_plus", "ROI_Spacing", "R_IGD"}


def holm(p_values: Sequence[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    if len(p) == 0:
        return p
    order = np.argsort(p, kind="mergesort")
    adjusted = np.empty_like(p)
    running = 0.0
    for position, index in enumerate(order):
        running = max(running, (len(p) - position) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def rank_biserial(differences: np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation; positive favours the candidate."""
    d = np.asarray(differences, dtype=float)
    d = d[~np.isclose(d, 0.0, rtol=0.0, atol=1e-15)]
    if len(d) == 0:
        return 0.0
    ranks = rankdata(np.abs(d))
    positive = float(np.sum(ranks[d > 0]))
    negative = float(np.sum(ranks[d < 0]))
    return (positive - negative) / (positive + negative)


def desentinelise(metrics: pd.DataFrame) -> pd.DataFrame:
    """Replace +inf with a large finite sentinel, separately per metric.

    R_IGD is defined as +inf when Li-Deb's composite prescreen finds an arm's
    entire approximation weakly dominated by another arm in the family (see
    r_metrics.r_metric_values): a designed sentinel for "screened out", not a
    numerical accident.  Wilcoxon assumes finite, rankable differences, so
    mixing raw +/-inf with finite differences inside one paired sample is
    undefined.  The replacement is ten times the largest finite value observed
    anywhere in the column, which ranks strictly worse than every finite
    observation while keeping two sentinel values tied at a real difference of
    zero, exactly the semantics "screened out" is meant to carry.
    """
    metrics = metrics.copy()
    for metric in METRICS:
        finite = metrics.loc[np.isfinite(metrics[metric]), metric]
        sentinel = 10.0 if finite.empty else 10.0 * float(finite.max())
        is_inf = np.isinf(metrics[metric])
        if is_inf.any():
            metrics.loc[is_inf, metric] = sentinel
    return metrics


def paired_tests(metrics: pd.DataFrame, candidate: str) -> pd.DataFrame:
    metrics = desentinelise(metrics)
    arms = [a for a in metrics["arm"].unique() if a != candidate]
    rows = []
    for instance in sorted(metrics["instance"].unique()):
        local = metrics[metrics["instance"] == instance]
        n_obj = int(local["n_obj"].iloc[0])
        for opponent in arms:
            for metric in METRICS:
                pair = (local[local["arm"].isin([candidate, opponent])]
                        .pivot(index="seed", columns="arm", values=metric)
                        .dropna())
                if len(pair) < 2 or candidate not in pair or opponent not in pair:
                    continue
                # Orient so that a positive difference always favours the
                # candidate, whichever direction the metric improves in.
                raw = pair[candidate].to_numpy() - pair[opponent].to_numpy()
                signed = -raw if metric in LOWER_IS_BETTER else raw
                wins = int(np.sum(signed > 1e-12))
                losses = int(np.sum(signed < -1e-12))
                ties = int(len(signed) - wins - losses)
                if np.allclose(signed, 0.0):
                    p_value = 1.0
                else:
                    try:
                        p_value = float(
                            wilcoxon(signed, zero_method="pratt",
                                     alternative="two-sided").pvalue)
                    except ValueError:
                        p_value = 1.0
                rows.append({
                    "instance": instance, "n_obj": n_obj, "opponent": opponent,
                    "metric": metric, "seeds": int(len(signed)),
                    "win": wins, "tie": ties, "loss": losses,
                    "median_candidate": float(np.median(pair[candidate])),
                    "median_opponent": float(np.median(pair[opponent])),
                    "p_raw": p_value,
                    "effect_size": rank_biserial(signed),
                })
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["p_holm_global"] = holm(frame["p_raw"].to_numpy())
    frame["p_holm_within"] = frame.groupby(["instance", "metric"])["p_raw"].transform(holm)
    frame["significant"] = frame["p_holm_global"] < 0.05
    frame["favours_candidate"] = frame["effect_size"] > 0
    return frame


def summarise(tests: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (opponent, metric), group in tests.groupby(["opponent", "metric"]):
        significant = group[group["significant"]]
        rows.append({
            "opponent": opponent, "metric": metric,
            "instances": len(group),
            "sig_for_candidate": int((significant["effect_size"] > 0).sum()),
            "sig_against": int((significant["effect_size"] < 0).sum()),
            "median_effect": float(group["effect_size"].median()),
        })
    return pd.DataFrame(rows)



AXES = ("ROI_IGD_plus", "Global_IGD_plus")
KEYS = ("instance", "seed")
N = 1e-12


def joint_ranks(table, arms):
    pivots = [table.pivot(index=list(KEYS), columns="arm", values=metric).reindex(columns=arms)
              for metric in AXES]
    complete = pivots[0].notna().all(axis=1) & pivots[1].notna().all(axis=1)
    ranks = [p.loc[complete].rank(axis=1) for p in pivots]
    means = [r.groupby(level="seed").mean() for r in ranks]
    records = []
    for arm in arms:
        weak = means[0].le(means[0][arm], axis=0) & means[1].le(means[1][arm], axis=0)
        strict = means[0].lt(means[0][arm], axis=0) | means[1].lt(means[1][arm], axis=0)
        records.append(dict(arm=arm, ROI_IGD_plus_rank=ranks[0][arm].mean(),
                            Global_IGD_plus_rank=ranks[1][arm].mean(),
                            frontier_seeds=int((~(weak & strict).any(axis=1)).sum()),
                            valid_cells=len(ranks[0])))
    return records



def orient(a, b, metric):
    return b - a if metric in LOWER_IS_BETTER else a - b



def paired(first, second, metric, tol=N):
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    d = orient(a, b, metric)
    d[np.abs(d) <= tol] = 0.0
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    if not np.isfinite(d).all():
        raise ValueError(f"Nonfinite paired differences for {metric}.")
    p = float(wilcoxon(d, zero_method="pratt", alternative="two-sided").pvalue) if np.any(d) else 1.0
    return dict(n_pairs=len(d), win=wins, tie=len(d) - wins - losses, loss=losses,
                median_first=float(np.median(a)) if len(a) else np.nan,
                median_second=float(np.median(b)) if len(b) else np.nan,
                p_raw=p, rank_biserial=rank_biserial(d))



def exact_log_ratio_test(ratio):
    """Enumerate all sign assignments for the valid instance-level signed ranks."""
    ratio = np.asarray(ratio, dtype=float)
    logs = np.log(ratio[np.isfinite(ratio) & (ratio > 0)])
    if not len(logs):
        return 0, np.nan
    if len(logs) == 1:
        return 1, 1.0
    p = (wilcoxon(logs, zero_method="pratt", method=PermutationMethod(n_resamples=np.inf)).pvalue
         if np.any(logs) else 1.0)
    return len(logs), float(p)



def shift_pair(candidate, other):
    finite = np.concatenate([candidate[np.isfinite(candidate)], other[np.isfinite(other)]])
    sentinel = 10.0 * max(1.0, finite.max(initial=0.0))
    delta = np.where(np.isinf(other), sentinel, other) - np.where(np.isinf(candidate), sentinel, candidate)
    p = 1.0 if np.allclose(delta, 0.0, rtol=0., atol=1e-15) else wilcoxon(
        delta, zero_method='pratt', alternative='two-sided',
    ).pvalue
    return dict(n=len(delta), wins=int((delta > 1e-15).sum()), losses=int((delta < -1e-15).sum()),
                p_raw=float(p), effect=rank_biserial(delta))


def main():
    """Recompute paired comparisons from a generated metrics table."""
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--candidate", default="DC-PNSGA-II")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = pd.read_csv(args.metrics)
    required = {"instance", "seed", "arm", "n_obj", *METRICS}
    missing = required.difference(rows.columns)
    if missing:
        parser.error(f"Missing columns: {', '.join(sorted(missing))}")
    if "degraded" in rows:
        rows = rows.loc[~rows.degraded.astype("boolean").fillna(False)]
    if args.candidate not in rows.arm.unique():
        parser.error("The candidate does not appear among valid runs.")
    tests = paired_tests(rows, args.candidate)
    if tests.empty:
        parser.error("No metric has at least two valid seed pairs.")
    tests["p_holm_metric"] = tests.groupby("metric")["p_raw"].transform(holm)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tests.to_csv(args.output, index=False)
    print(f"Wrote {len(tests)} paired tests to {args.output}.")


if __name__ == "__main__":
    main()
