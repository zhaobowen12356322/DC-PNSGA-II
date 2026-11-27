# DC-PNSGA-II

Research code for *A Dual-Channel Selection Evolutionary Algorithm for Preference-Based Multi-Objective Optimization and Coastal Breakwater Design*.

DC-PNSGA-II divides a fixed survivor budget between global Pareto-front coverage and a preferred region of interest (ROI). It uses online robust normalization, dimension-adaptive regional truncation, and dual-criterion mating from the merged parent pool.

This repository covers **Sections 3–5** (core algorithm, comparison methods, indicators, and reproduction commands for the 39 ZDT, DTLZ, and WFG benchmark instances) and includes the three coastal-breakwater SPH response tables from **Section 6** under [`data/`](data/README.md). Additional DualSPHysics wave-flume configurations and surrogate workflows are available from the corresponding author upon reasonable request.

## Install

Use Python 3.10. The pinned dependencies were verified with Python 3.10.19. From the repository root, create a virtual environment:

```sh
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux or macOS. Install the pinned dependencies:

```sh
python -m pip install -r requirements.txt
```

## Quick start

```sh
python experiments/quick_demo.py
```

Allow about 30 seconds on a recent workstation. The demo compares NSGA-II-PH, MOCA-PD-IR, and DC-PNSGA-II on ZDT3 and three-objective DTLZ2 using seed `20260721`. It runs six searches at the paper's budgets and prints ROI counts, ROI-IGD+, Global-IGD+, ROI-HV, and Global-HV.

## Reproduce the benchmark tables

```sh
python experiments/reproduce.py --workers 4
```

The full experiment matrix can take hours. Runtime comparisons run serially. The commands below run individual studies. Use `--output` to override the default output directory under `outputs/`.

| Tables | Command | Main outputs |
| --- | --- | --- |
| 5–6 | `python experiments/run_main_benchmark.py` | `table_5_ranks.csv`, `table_6_ranks.csv`, `table_6_significant_wins_losses.csv`, paired tests and MPCEP sensitivity |
| 7, 10 | `python experiments/run_mechanism_ablation.py --study capacity` | `table_7_capacity.csv`, `table_10_operator_interaction.csv`, normalized losses and win rates by seed |
| 8–9 | `python experiments/run_mechanism_ablation.py --study coordinates` | `table_8_online_compression.csv`, `table_9_coordinate_intervention.csv`, coordinate traces and the online Holm family |
| 11 | `python experiments/run_mechanism_ablation.py --study mating` | `table_11_mating.csv`, paired mating scores and 21-test Holm adjustment |
| 12 | `python experiments/run_preference_shift.py` | `table_12_ranks.csv`, paired shift statistics |
| 13 | `python experiments/run_runtime_diag.py --study volume` | `table_13_intersection_volume.csv` |
| 14–15 | `python experiments/run_runtime_diag.py --study runtime` | `table_14_serial_time.csv`, `table_15_runtime_breakdown.csv`, timings by seed |
| 16 | `python experiments/run_runtime_diag.py --study sampler` | `table_16_sampler_mixing.csv`, diagnostics for all tested positions |

Omit `--study` to run all studies in the selected entry point. The combined mechanism command shares identical searches within each paired block. For a short pipeline check, use a reduced budget and select instance keys and seeds:

```sh
python experiments/run_main_benchmark.py --instances zdt3_m2 dtlz2_m3 --seeds 20260721 20260722 --budget 500
python -m unittest discover -s tests
```

## Reproduction protocol

- Each paired group starts from the same 100 decision vectors. The main comparison uses seeds `20260721` through `20260740`. The capacity, mechanism, and preference-shift studies use the first ten. Budgets are 25,000, 50,000, and 100,000 evaluations for two, three, and five or more objectives, respectively.
- The formal scorer uses one evaluation reference per instance and preference position. ZDT and DTLZ samples are regenerated. Three JSON files contain the exact WFG evaluation grids used in the paper because the original generator used an unfixed random stream. Use `generate_reference_front()` in `experiments/reference_fronts.py` to generate a new deterministic WFG grid. The matched R-NSGA-III direction templates are also frozen as JSON for portable replay.
- The control and ablation builders are in `experiments/protocol.py`. Set `dc_options={"ratio": 0.05}` for a 5/95 split, `fixed_coordinates=True` for the reference-coordinate intervention, and `dc_options={"robust": False}` to disable both the Tukey cap and historical ideal update. The available variant names are `DC-PNSGA-II-Niche`, `DC-PrefMate`, `DC-GlobalMate`, and `DC-Isolated`.
- MOCA-PD-IR and MPCEP-Online-IR independently implement the published algorithms. Their adapters count every evaluation, including local trials. MPCEP-Online-IR uses evaluated solutions for guidance. The oracle-assisted `MPCEP-IR-PF` sensitivity control uses the analytic front in two and three objectives. Use `--native-archives` to add uncapped MOCA-PD and MPCEP IGD+ scores. The main comparison uses capped outputs. Table 12 reuses the center run of MPCEP-Online-IR across preference shifts.
- The runners preserve the variation settings of the archived searches, including native settings in several baselines. Regional spacing is labeled `ROI_Spacing` in the output. The main significance counts use the archived global Holm family. The paired-test output also includes corrections within each indicator and within each instance and indicator. R-HV and R-IGD use joint prescreening within each paired family. Runtime values depend on the processor and software environment.

To repeat the paired tests on a generated benchmark table, use:

```sh
python -m metrics.stats_test outputs/main/metrics.csv --output outputs/main/retested.csv
```

## Acknowledgements

The independent implementations follow Zhou, Du, and Arai (2023) for MOCA-PD and Xu, Xu, Wang, and Li (2026) for MPCEP. [MOCA-PD paper](https://doi.org/10.1016/j.swevo.2023.101349) · [MPCEP paper](https://doi.org/10.1016/j.swevo.2026.102534)

This work uses [pymoo](https://github.com/anyoptimization/pymoo) for benchmark problems, evolutionary operators, and several comparison methods.

## Citation

```bibtex
@article{zhao2026dcpnsgaii,
  author  = {Zhao, Bowen},
  title   = {A Dual-Channel Selection Evolutionary Algorithm for Preference-Based Multi-Objective Optimization and Coastal Breakwater Design},
  journal = {Swarm and Evolutionary Computation},
  year    = {2026}
}
```

## License

Released under the MIT License. See [LICENSE](LICENSE).
