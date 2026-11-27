"""Reproduce the main ZDT/DTLZ/WFG comparison (Tables 5 and 6)."""

if __package__ in (None, ""):
    from _launch import enable_direct_execution

    enable_direct_execution()

import argparse

import pandas as pd

from experiments.protocol import (
    DC, MAIN_ARMS, MAIN_SEEDS, ONLINE, ORACLE, PREFERENCE_ARMS, add_run_options,
    evaluation_reference, execute_blocks, run_search, write_table,
)
from experiments.reference_fronts import INSTANCES
from metrics.scoring import native_igd, score_fronts
from metrics.stats_test import holm, joint_ranks, paired_tests, summarise


def run_block(job):
    key, seed, arms, budget, sensitivity, native_archives = job
    reference = evaluation_reference(key)
    fronts, records, native = {}, {}, {}
    candidates = (*arms, ORACLE) if sensitivity and INSTANCES[key].n_obj <= 3 else arms
    for arm in candidates:
        F, archive, record = run_search(key, seed, arm, budget=budget)
        records[arm] = record
        if not record["degraded"]:
            fronts[arm] = F
        if native_archives and archive is not None:
            native[arm] = archive
    main = {arm: F for arm, F in fronts.items() if arm != ORACLE}
    metrics = score_fronts(main, reference)
    rows = [dict(**records[arm], **metrics.get(arm, {})) for arm in arms]
    auxiliary = {}
    if ORACLE in fronts:
        subset = {arm: fronts[arm] for arm in (DC, ONLINE, ORACLE) if arm in fronts}
        auxiliary = score_fronts(subset, reference)
    native_rows = [
        dict(instance=key, seed=seed, arm=arm, n_obj=INSTANCES[key].n_obj, **native_igd(F, reference))
        for arm, F in native.items()
    ]
    if native_rows and DC in main:
        native_rows.append(dict(instance=key, seed=seed, arm=DC, n_obj=INSTANCES[key].n_obj,
                                **native_igd(main[DC], reference)))
    print(f"Finished {key} seed {seed}", flush=True)
    return rows, [dict(**records[arm], **values) for arm, values in auxiliary.items()], native_rows


def scope_rows(frame):
    yield "all", frame
    for name, mask in (("m_le_3", frame.n_obj.le(3)), ("m_ge_5", frame.n_obj.ge(5))):
        if mask.any():
            yield name, frame.loc[mask]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_options(parser, keys=INSTANCES, seeds=MAIN_SEEDS, folder="main")
    parser.add_argument("--arms", nargs="+", choices=MAIN_ARMS, default=MAIN_ARMS,
                        help="Run a subset of the ten main algorithms.")
    parser.add_argument("--native-archives", action="store_true",
                        help="Evaluate uncapped MOCA-PD and MPCEP native archives as a sensitivity analysis.")
    parser.add_argument("--no-pf-sensitivity", action="store_true",
                        help="Skip the separate low-dimensional MPCEP-IR-PF sensitivity runs.")
    args = parser.parse_args()
    jobs = [(key, seed, tuple(args.arms), args.budget,
             not args.no_pf_sensitivity and ONLINE in args.arms, args.native_archives)
            for key in args.instances for seed in args.seeds]
    blocks = execute_blocks(run_block, jobs, args.workers)
    rows, auxiliary, native = ([row for block in blocks for row in block[i]] for i in range(3))
    write_table(args.output, "metrics", rows)
    table = pd.DataFrame(rows)
    valid = table.loc[~table.degraded]
    panels = ((5, tuple(arm for arm in PREFERENCE_ARMS if arm in args.arms)),
              (6, tuple(args.arms)))
    for number, arms in panels:
        if not arms or valid.empty:
            continue
        ranks = [dict(stratum=scope, **row) for scope, block in scope_rows(valid)
                 for row in joint_ranks(block, arms)]
        write_table(args.output, f"table_{number}_ranks", ranks)
    if DC in args.arms and not valid.empty:
        tests = paired_tests(valid, DC)
        if not tests.empty:
            tests["p_holm_metric"] = tests.groupby("metric")["p_raw"].transform(holm)
            write_table(args.output, "wilcoxon_holm", tests)
            summary = [summarise(block).assign(stratum=scope) for scope, block in scope_rows(tests)]
            write_table(args.output, "table_6_significant_wins_losses", pd.concat(summary))
    if auxiliary:
        write_table(args.output, "mpcep_pf_sensitivity", auxiliary)
        frame = pd.DataFrame(auxiliary)
        if DC in frame.arm.unique():
            tests = paired_tests(frame, DC)
            if not tests.empty:
                write_table(args.output, "mpcep_pf_wilcoxon_holm", tests)
        if frame.arm.isin((ONLINE, ORACLE)).any():
            tests = paired_tests(frame.loc[frame.arm.isin((ONLINE, ORACLE))], ONLINE)
            if not tests.empty:
                write_table(args.output, "mpcep_pf_vs_online", tests)
    if native:
        write_table(args.output, "native_archive_igd", native)
        frame = pd.DataFrame(native)
        if DC in frame.arm.unique():
            for metric in ("ROI_HV", "ROI_Spacing", "Global_HV", "R_HV", "R_IGD"):
                frame[metric] = float("nan")
            tests = paired_tests(frame, DC)
            if not tests.empty:
                write_table(args.output, "native_archive_wilcoxon_holm", tests)


if __name__ == "__main__":
    main()
