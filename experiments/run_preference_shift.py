"""Reproduce preference shifts with paired seeds and reused online MPCEP fronts."""

if __package__ in (None, ""):
    from _launch import enable_direct_execution

    enable_direct_execution()

import argparse

import pandas as pd

from experiments.protocol import (
    DC, ONLINE, POSITIONS, PREFERENCE_ARMS, SHIFT_ARMS, SHIFT_KEYS, SHORT_SEEDS,
    add_run_options, evaluation_reference, execute_blocks, run_search, write_table,
)
from experiments.run_main_benchmark import scope_rows
from metrics.scoring import score_fronts
from metrics.stats_test import AXES, holm, joint_ranks, shift_pair


def run_block(job):
    key, seed, arms, budget = job
    if ONLINE in arms:
        online = run_search(key, seed, ONLINE, budget=budget)
    original = {}
    rows, relocation = [], []
    for shift in POSITIONS:
        ref = evaluation_reference(key, shift)
        runs = {arm: online if arm == ONLINE else run_search(key, seed, arm, shift, budget)
                for arm in arms}
        fronts = {arm: run[0] for arm, run in runs.items()}
        scores = score_fronts(fronts, ref, igd_only=True)
        if shift == 0.0:
            original = fronts
        else:
            old = score_fronts(original, ref, igd_only=True)
            relocation.extend(dict(instance=key, seed=seed, arm=arm, shift=shift,
                                   targeted=scores[arm]["ROI_IGD_plus"],
                                   centered=old[arm]["ROI_IGD_plus"])
                              for arm in arms if arm != ONLINE)
        for arm in arms:
            record = {**runs[arm][2], **scores[arm], "shift": shift,
                      "reused_center_search": arm == ONLINE and shift != 0.0}
            rows.append(record)
    return rows, relocation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_options(parser, keys=SHIFT_KEYS, seeds=SHORT_SEEDS, folder="preference_shift")
    parser.add_argument("--arms", nargs="+", choices=SHIFT_ARMS, default=SHIFT_ARMS)
    args = parser.parse_args()
    jobs = [(key, seed, tuple(args.arms), args.budget) for key in args.instances for seed in args.seeds]
    blocks = execute_blocks(run_block, jobs, args.workers)
    data = pd.DataFrame([row for rows, _ in blocks for row in rows])
    relocation = pd.DataFrame([row for _, rows in blocks for row in rows])
    ranks, tests = [], []
    for shift, panel in data.groupby("shift"):
        for family, order in (("all", SHIFT_ARMS), ("geometric", PREFERENCE_ARMS)):
            arms = tuple(arm for arm in order if arm in args.arms)
            if not arms:
                continue
            for scope, block in scope_rows(panel):
                ranks.extend(dict(shift=shift, family=family, stratum=scope, **row)
                             for row in joint_ranks(block, arms))
            if DC not in arms:
                continue
            for metric in AXES:
                pivot = panel.pivot(index=["instance", "seed"], columns="arm", values=metric)
                for instance, cells in [("all", pivot), *pivot.groupby(level="instance")]:
                    pairs = [dict(shift=shift, family=family, instance=instance, metric=metric,
                                  opponent=arm, **shift_pair(cells[DC].to_numpy(), cells[arm].to_numpy()))
                             for arm in arms if arm != DC]
                    tests.extend(dict(**row, p_holm=p) for row, p in zip(pairs, holm([r["p_raw"] for r in pairs])))
    write_table(args.output, "metrics", data)
    write_table(args.output, "table_12_ranks", ranks)
    if tests:
        write_table(args.output, "preference_shift_wilcoxon_holm", tests)
    if not relocation.empty:
        comparisons = []
        for (shift, arm), block in relocation.groupby(["shift", "arm"]):
            finite = block.targeted.notna() & block.centered.gt(0)
            ratios = (block.loc[finite, "targeted"] / block.loc[finite, "centered"]).replace(float("inf"), float("nan"))
            comparisons.append(dict(shift=shift, arm=arm, median_ratio=ratios.median(),
                                    **shift_pair(block.targeted.to_numpy(), block.centered.to_numpy())))
        movement = pd.DataFrame(comparisons)
        movement["p_holm"] = holm(movement.p_raw)
        write_table(args.output, "targeted_vs_centered", movement)


if __name__ == "__main__":
    main()
