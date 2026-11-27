"""Reproduce capacity, coordinate, truncation, and mating results (Tables 7-11)."""

if __package__ in (None, ""):
    from _launch import enable_direct_execution

    enable_direct_execution()

import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from experiments._diagnostics import TRACE_COLUMNS, Trace
from experiments.protocol import (
    DC, MATING_VARIANTS, MECHANISM_KEYS, SHORT_SEEDS, add_run_options, evaluation_reference,
    execute_blocks, run_search, write_table,
)
from experiments.reference_fronts import INSTANCES
from metrics.indicators import ROI_SPACING_DEGENERATE
from metrics.scoring import score_fronts
from metrics.stats_test import (
    LOWER_IS_BETTER, METRICS, N, desentinelise, exact_log_ratio_test, holm, orient, paired,
)


RATIOS = (0.25, 0.375, 0.5, 0.625, 0.75)
NICHE_RATIOS = (0.25, 0.5, 0.75)
CURVES = ("ROI_IGD_plus", "ROI_HV", "Global_IGD_plus", "Global_HV")
COORD_COLUMNS = ("scale_error", "projection_error", "anchor_gap", "membership_disagreement",
                 "eval_roi_share", "ideal_error")


def run_block(job):
    key, seed, budget, study = job
    reference = evaluation_reference(key)
    cache, records, traces = {}, {}, []

    def search(ratio=0.5, operator="targets", robust=True, coordinate=False, arm=DC, trace=None):
        tag = (ratio, operator, robust, coordinate, arm)
        if tag not in cache:
            cache[tag], _, records[tag] = run_search(
                key, seed, arm, budget=budget, fixed_coordinates=coordinate, callback=trace,
                dc_options=dict(ratio=ratio, operator=operator, robust=robust),
            )
        return tag

    def score(tags, r_metrics):
        fronts = {name: cache[tag] for name, tag in tags.items()}
        scored = score_fronts(fronts, reference, r_metrics=r_metrics)
        return [dict(**records[tag], variant=name, **scored[name]) for name, tag in tags.items()]

    results = {}
    if key in MECHANISM_KEYS and study in ("all", "coordinates"):
        coord = {}
        for fixed in (False, True):
            for ratio in (0.5, 0.05):
                trace = Trace(key, reference)
                name = f"{'reference' if fixed else 'online'}_{ratio:.3f}"
                coord[name] = search(ratio, coordinate=fixed, trace=trace)
                traces.extend(dict(instance=key, seed=seed, variant=name, **dict(zip(TRACE_COLUMNS, row)))
                              for row in trace.trace)
        results["coordinates"] = score(coord, r_metrics=True)
        family = {"A0": coord["online_0.500"], "A1": coord["online_0.050"],
                  "A5": search(robust=False)}
        if INSTANCES[key].n_obj > 2:
            family["A3"] = search(operator="niche")
        results["online_ablation"] = score(family, r_metrics=True)
        results["coordinate_trace"] = traces

    if study in ("all", "capacity"):
        scan = {f"targets_{rho:.3f}": search(rho) for rho in RATIOS}
        if INSTANCES[key].n_obj > 2:
            scan.update({f"niche_{rho:.3f}": search(rho, operator="niche") for rho in NICHE_RATIOS})
        results["capacity"] = score(scan, r_metrics=False)

    if key in MECHANISM_KEYS and study in ("all", "mating"):
        tags = {arm: search(arm=arm) for arm in (DC, *MATING_VARIANTS)}
        results["mating"] = score(tags, r_metrics=True)

    print(f"Finished {key} seed {seed}", flush=True)
    return results


def group_label(n_obj):
    return "2" if n_obj == 2 else "3" if n_obj == 3 else "5-10"


def capacity_tables(table, output):
    table[["operator", "ratio"]] = table.variant.str.split("_", expand=True)
    table["ratio"] = table.ratio.astype(float)
    table["stratum"] = table.n_obj.map(group_label)
    targets = table.loc[table.operator.eq("targets")]
    curves, interactions, wins, constants = [], [], [], []
    for metric in CURVES:
        grid = targets.pivot(index=["instance", "seed", "stratum"], columns="ratio", values=metric)
        oriented = grid if metric in LOWER_IS_BETTER else -grid
        minimum = oriented.min(axis=1)
        spans = oriented.max(axis=1) - minimum
        constants.append(grid.index[spans == 0].to_frame(index=False).assign(metric=metric))
        normalized = oriented.sub(minimum, axis=0).div(spans.replace(0, np.nan), axis=0)
        for stratum in ("all", *table.stratum.unique()):
            cells = normalized if stratum == "all" else normalized.xs(stratum, level="stratum")
            for seed, block in cells.groupby(level="seed"):
                curves.extend(dict(stratum=stratum, metric=metric, seed=seed, ratio=ratio,
                                   loss=block[ratio].mean(), valid_instances=block[ratio].count())
                              for ratio in RATIOS)
        for stratum in ("3", "5-10"):
            for seats in (75, 50, 25):
                sub = table.loc[table.stratum.eq(stratum) & table.ratio.eq(1 - seats / 100)]
                if sub.empty:
                    continue
                grid = sub.pivot(index=["instance", "seed"], columns="operator", values=metric)
                rates = (orient(grid.targets, grid.niche, metric) > N).groupby(level="seed").mean()
                wins.extend(dict(stratum=stratum, roi_budget=seats, metric=metric, seed=seed, win_rate=rate)
                            for seed, rate in rates.items())
                interactions.append(dict(stratum=stratum, roi_budget=seats, metric=metric,
                                         win_mean=rates.mean(), win_sd=rates.std(ddof=1),
                                         **paired(grid.targets, grid.niche, metric)))
    curves = pd.DataFrame(curves)
    summary = (curves.groupby(["stratum", "metric", "ratio"], sort=False)
               .agg(median=("loss", "median"), q25=("loss", lambda s: s.quantile(0.25)),
                    q75=("loss", lambda s: s.quantile(0.75)), min_valid=("valid_instances", "min"))
               .reset_index())
    write_table(output, "table_7_capacity", summary)
    write_table(output, "capacity_seed_losses", curves)
    write_table(output, "capacity_constant_cells", pd.concat(constants, ignore_index=True))
    if interactions:
        result = pd.DataFrame(interactions)
        result["p_holm"] = holm(result.p_raw)
        write_table(output, "table_10_operator_interaction", result)
        write_table(output, "operator_seed_win_rates", wins)


def paired_variants(table, control, variants):
    table = desentinelise(table)
    rows = []
    for variant in variants:
        sub = table.loc[table.variant.isin([control, variant])]
        if variant not in sub.variant.unique():
            continue
        for metric in METRICS:
            grid = sub.pivot(index=["instance", "seed"], columns="variant", values=metric)
            grid = grid[[control, variant]].dropna()
            nominal = len(grid)
            if metric == "ROI_HV":
                grid = grid.loc[~(grid.abs().lt(N).all(axis=1)
                                  & (grid.index.get_level_values("instance") == "wfg1_m3"))]
            if metric == "ROI_Spacing":
                grid = grid.loc[~grid.eq(ROI_SPACING_DEGENERATE).any(axis=1)]
            stat = paired(grid[control], grid[variant], metric)
            base = stat["median_first"]
            change = (stat["median_second"] / base - 1) * 100 if abs(base) > N else np.nan
            rows.append(dict(variant=variant, metric=metric, nominal_pairs=nominal, change_pct=change, **stat))
    result = pd.DataFrame(rows)
    result["p_holm"] = holm(result.p_raw)
    result["conclusion"] = np.where(result.p_holm >= 0.05, "No significant difference",
                                   np.where(result.rank_biserial > 0, "Control better", "Variant better"))
    return result


def median_or_nan(values):
    observed = values.dropna()
    return observed.median() if len(observed) else np.nan


def coordinate_tables(table, trace, output):
    final = trace.loc[trace.evaluations.eq(trace.groupby(["instance", "seed", "variant"])
                                                      .evaluations.transform("max"))]
    columns = ["instance", "seed", "variant", "evaluations"]
    both = desentinelise(table).merge(final[columns + list(COORD_COLUMNS)], on=columns,
                                     validate="one_to_one")
    pairs = [both.instance, both.seed, both.variant.str.split("_").str[0]]
    spacing = both.ROI_Spacing.eq(ROI_SPACING_DEGENERATE).groupby(pairs).transform("any")
    both.loc[spacing, "ROI_Spacing"] = np.nan
    zero_hv = both.ROI_HV.abs().lt(N).groupby(pairs).transform("all")
    both.loc[zero_hv & both.instance.eq("wfg1_m3"), "ROI_HV"] = np.nan
    measures = [*METRICS, *COORD_COLUMNS]
    grids = both.pivot(index=["instance", "seed"], columns="variant", values=measures)
    rows = []
    for key, block in grids.groupby(level="instance"):
        row = dict(instance=key)
        for metric in measures:
            grid = block[metric]
            for variant in grid:
                row[f"{metric}__{variant}"] = median_or_nan(grid[variant])
            row[f"delta_{metric}"] = median_or_nan(grid["online_0.050"] - grid["online_0.500"])
        for space in ("online", "reference"):
            for metric in METRICS:
                a = row[f"{metric}__{space}_0.500"]
                b = row[f"{metric}__{space}_0.050"]
                row[f"{space}_{metric}_ratio"] = b / a if a > 0 and b > 0 else np.nan
        roi = block["ROI_IGD_plus"]
        online = np.log(roi["online_0.050"] / roi["online_0.500"])
        fixed = np.log(roi["reference_0.050"] / roi["reference_0.500"])
        row["roi_paired_interaction_median_log"] = (fixed - online).median()
        row["roi_igd_seed_losses"] = (online > 0).sum()
        rows.append(row)
    result = pd.DataFrame(rows).sort_values("online_ROI_IGD_plus_ratio")
    write_table(output, "table_9_coordinate_intervention", result)
    tests = []
    for metric in METRICS:
        grid = grids[metric][["online_0.500", "online_0.050"]].dropna()
        first, second = (grid[col] for col in grid)
        eligible = first.gt(0) & second.gt(0)
        ratios = result[f"online_{metric}_ratio"]
        count, p = exact_log_ratio_test(ratios)
        tests.append(dict(metric=metric, paired_ratio_median=median_or_nan(second[eligible] / first[eligible]),
                          instance_ratio_median=median_or_nan(ratios), instance_exact_n=count,
                          instance_exact_p=p, **paired(first, second, metric)))
    write_table(output, "coordinate_ratio_tests", tests)
    interaction_n, interaction_p = exact_log_ratio_test(np.exp(result.roi_paired_interaction_median_log))
    detail = [dict(diagnostic=name, spearman=spearmanr(result[f"delta_{name}"],
                                                       result.online_ROI_IGD_plus_ratio).statistic)
              for name in COORD_COLUMNS] if len(result) >= 2 else []
    write_table(output, "coordinate_interaction_summary", [
        dict(instance_pairs=interaction_n, p_exact=interaction_p,
             median_interaction_ratio=np.exp(result.roi_paired_interaction_median_log).median(),
             **{row["diagnostic"]: row["spearman"] for row in detail})])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_options(parser, keys=INSTANCES, seeds=SHORT_SEEDS, folder="mechanisms")
    parser.add_argument("--study", choices=("all", "capacity", "coordinates", "mating"), default="all")
    args = parser.parse_args()
    keys = args.instances
    if args.study in ("coordinates", "mating"):
        keys = tuple(key for key in keys if key in MECHANISM_KEYS)
        if not keys:
            parser.error("This study requires at least one mechanism instance.")
    jobs = [(key, seed, args.budget, args.study) for key in keys for seed in args.seeds]
    blocks = execute_blocks(run_block, jobs, args.workers)
    names = dict.fromkeys(name for block in blocks for name in block)
    data = {name: pd.DataFrame([row for block in blocks for row in block.get(name, ())])
            for name in names}
    for name, frame in data.items():
        write_table(args.output, name, frame)
    if "capacity" in data:
        capacity_tables(data["capacity"], args.output)
    if "coordinates" in data:
        tests = paired_variants(data["online_ablation"], "A0", ("A1", "A3", "A5"))
        write_table(args.output, "online_mechanism_holm", tests)
        write_table(args.output, "table_8_online_compression", tests.loc[tests.variant.eq("A1")])
        coordinate_tables(data["coordinates"], data["coordinate_trace"], args.output)
    if "mating" in data:
        write_table(args.output, "table_11_mating", paired_variants(data["mating"], DC, MATING_VARIANTS))


if __name__ == "__main__":
    main()
