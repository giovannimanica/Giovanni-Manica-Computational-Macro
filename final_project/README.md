# McCall search with separation and French industry pay grids

Giovanni Manica, Computational Macroeconomics, final project, December 2026.

The project extends the McCall model with separation of the QuantEcon lecture *Job Search II*
to the French wage floors: the national minimum wage (SMIC) and the pay grids of the
industry-level collective agreements. The model is calibrated to the French labour market
and to two industries, food retail and metallurgy, and is used to compare a SMIC increase when
the industry grid stays fixed and when it is renegotiated. The model, the method and the
results are described in `writeup/project.pdf`.

## How to run

From this folder:

```
julia --project=. run_all.jl
```

The code uses Julia 1.12.7, and `Manifest.toml` fixes the version of every package. The first
run installs and precompiles the packages, which takes a few minutes; after that, `run_all.jl`
takes about 40 seconds. It rebuilds all the results from scratch and writes them to `output/`.
The only random part is the simulation check, whose seeds are set at the top of `run_all.jl`.

A quick smoke test, which takes a few seconds:

```
julia --project=. test/runtests.jl
```

## What is in `output/`

- `checks.txt`: the log of every step: the check against the lecture (reservation wage
  11.8644), the calibration, the continuity and smoothing checks, the industry calibrations,
  the simulation check and the SMIC experiment.
- `tables/calibration.tex`: Table 1 of the write-up.
- `tables/simulation_check.tex`: steady-state formulas against simulation (mean and standard
  error across seeds).
- `tables/experiment_*.csv`: the SMIC experiment for each industry.
- `figures/continuity_check.pdf`, `figures/smic_experiment.pdf`: Figures 1 and 2.
- `numbers.tex`: every number quoted in the write-up, as a LaTeX macro.

## Files

- `run_all.jl`: the launch file.
- `src/model.jl`: the model: values of workers and firms, solution for one type, aggregation
  over types.
- `src/calibration.jl`: data, calibration, the two industries and the SMIC experiment.
- `src/checks.jl`: accuracy checks (lecture, simulation, continuity).
- `src/figures.jl`: figures and tables.
- `src/calibration_solver.jl`: the calibration wrapper written by Fabio, included unchanged.
- `data/targets.csv`: calibration targets and their sources (INSEE, OECD, DARES).
- `data/grids.csv`: the two pay grids (food retail, IDCC 2216, August 2024; metallurgy,
  IDCC 3248, January 2023), taken from my dataset of collective agreements.
- `writeup/`: the write-up, `project.tex` and `project.pdf`. It reads its numbers, table and
  figures from `output/`.

## Use of AI

Claude (Anthropic) assisted me in writing code, including the code that applies the calibration wrapper of calibration_solver.jl to my model. It also helped me concisely write this README file, generate the slides I used in the class presentation, and was used for a final sanity check of the overall project. 
