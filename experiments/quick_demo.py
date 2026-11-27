"""Run a paired ZDT3 and DTLZ2 comparison and print the indicators."""

if __package__ in (None, ""):
    from _launch import enable_direct_execution

    enable_direct_execution()

from time import perf_counter

from threadpoolctl import threadpool_limits

from experiments.protocol import BUDGETS, DC, MAIN_SEEDS, MOCA, PH, evaluation_reference, run_search
from experiments.reference_fronts import INSTANCES
from metrics.scoring import score_fronts


def main():
    started = perf_counter()
    seed = MAIN_SEEDS[0]
    arms = (PH, MOCA, DC)
    print(f"Paired demo | seed {seed} | full paper budgets: 25,000 (ZDT3), 50,000 (DTLZ2)", flush=True)
    print(f"{'Instance':<12} {'Algorithm':<16} {'ROI n':>5} {'ROI-IGD+':>10} "
          f"{'Global-IGD+':>11} {'ROI-HV':>9} {'Global-HV':>10}")
    with threadpool_limits(limits=1):
        for key in ("zdt3_m2", "dtlz2_m3"):
            budget = BUDGETS[INSTANCES[key].n_obj]
            fronts = {arm: run_search(key, seed, arm, budget=budget)[0] for arm in arms}
            for arm, row in score_fronts(fronts, evaluation_reference(key), r_metrics=False).items():
                print(f"{key:<12} {arm:<16} {row['ROI_count']:>5} {row['ROI_IGD_plus']:>10.5f} "
                      f"{row['Global_IGD_plus']:>11.5f} {row['ROI_HV']:>9.5f} {row['Global_HV']:>10.5f}",
                      flush=True)
    print(f"Completed six searches in {perf_counter() - started:.2f} s.")


if __name__ == "__main__":
    main()
