"""Reproduce the geometry, serial runtime, and sampler diagnostics (Tables 13-16)."""

if __package__ in (None, ""):
    from _launch import enable_direct_execution

    enable_direct_execution()

import argparse
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments._diagnostics import MODULES, Profile, geometry_probe, sample_diagnostics
from experiments.protocol import DC, MAIN_SEEDS, POP_SIZE, run_search, write_table


CENTER_CASES = ("zdt6_m2", "dtlz3_m3", "dtlz1_m5", "dtlz1_m8", "dtlz1_m10")
CASES = tuple((key, 0.0) for key in CENTER_CASES) + (("dtlz1_m10", 0.85), ("dtlz1_m10", 0.99))


def pin_single_processor():
    if hasattr(os, "sched_getaffinity"):
        chosen = min(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {chosen})
        return chosen
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        handle = kernel.GetCurrentProcess()
        mask, machine = ctypes.c_size_t(), ctypes.c_size_t()
        kernel.GetProcessAffinityMask.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t),
        ]
        kernel.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        if not kernel.GetProcessAffinityMask(handle, ctypes.byref(mask), ctypes.byref(machine)):
            raise ctypes.WinError(ctypes.get_last_error())
        bit = mask.value & -mask.value
        if not kernel.SetProcessAffinityMask(handle, bit):
            raise ctypes.WinError(ctypes.get_last_error())
        return bit.bit_length() - 1
    return None


def benchmark_runtime(cases, seeds, budget, output):
    wall, modules = [], []
    for key, shift in cases:
        for i, seed in enumerate(seeds):
            # Counterbalance execution order as in the three-arm timing runs.
            arms = ("NSGA-II", DC) if i % 3 == 2 else (DC, "NSGA-II")
            for arm in arms:
                front, _, row = run_search(key, seed, arm, shift=shift, budget=budget)
                wall.append(row)
                if arm == DC:
                    control = front
                print(f"{key} shift {shift:.2f} seed {seed} {arm}: {row['total_seconds']:.3f} s",
                      flush=True)
            profile = Profile()
            front, _, row = run_search(key, seed, DC, shift=shift, budget=budget, instrument=profile)
            np.testing.assert_array_equal(front, control)
            times = {name: profile.nanos[name] / 1e9 for name in MODULES}
            other = row["search_seconds"] - sum(times.values())
            if other < 0:
                raise RuntimeError("The sum of profiled modules exceeds the search time.")
            generations = row["evaluations"] // POP_SIZE
            modules.append(dict(**row, generations=generations, **times, other=other))

    raw = pd.DataFrame(wall)
    details = pd.DataFrame(modules)
    write_table(output, "serial_search_runs", raw)
    write_table(output, "serial_module_runs", details)
    rows = []
    for (key, shift), block in raw.groupby(["instance", "shift"], sort=False):
        times = block.pivot(index="seed", columns="arm", values="total_seconds")
        dc_init = block.loc[block.arm.eq(DC), "init_seconds"]
        rows.append(dict(instance=key, shift=shift, n_obj=block.n_obj.iloc[0],
                         dc_seconds=times[DC].median(), nsga2_seconds=times["NSGA-II"].median(),
                         dc_init_ms=dc_init.median() * 1000,
                         paired_time_ratio=(times[DC] / times["NSGA-II"]).median()))
    write_table(output, "table_14_serial_time", rows)

    stage_names = (*MODULES, "other")
    ms = details[list(stage_names)].div(details.generations, axis=0) * 1000
    ms = ms.assign(instance=details.instance, shift=details["shift"])
    means = ms.groupby(["instance", "shift"], sort=False).mean()
    shares = 100 * means.div(means.sum(axis=1), axis=0)
    breakdown = means.add_suffix("_ms_per_gen").join(shares.add_suffix("_share_pct")).reset_index()
    write_table(output, "table_15_runtime_breakdown", breakdown)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("all", "volume", "runtime", "sampler"), default="all")
    parser.add_argument("--instances", nargs="+", choices=CENTER_CASES, default=CENTER_CASES)
    parser.add_argument("--seeds", nargs="+", type=int, default=MAIN_SEEDS[:3])
    parser.add_argument("--budget", type=int, help="Override the FE budget for a pilot timing run.")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "outputs" / "runtime")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.study in ("all", "runtime"):
            cpu = pin_single_processor()
            print(f"Serial timing on {platform.system()} | logical CPU {cpu}", flush=True)
            benchmark_runtime([(key, shift) for key, shift in CASES if key in args.instances],
                              args.seeds, args.budget, args.output)
        if args.study in ("all", "volume"):
            write_table(args.output, "table_13_intersection_volume", geometry_probe())
        if args.study in ("all", "sampler"):
            diagnostics = pd.DataFrame(sample_diagnostics())
            write_table(args.output, "sampler_all_positions", diagnostics)
            write_table(args.output, "table_16_sampler_mixing",
                        diagnostics.loc[diagnostics.preference_position.isin((0.85, 0.99))])


if __name__ == "__main__":
    main()
