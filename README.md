# When Does a Few-Step Flow Policy Average Two Modes?

Code for a mini-project report in 430.758 Topics in Signal Processing (Generative Diffusion
Models), Fall 2026. It reproduces Lecture 24, Example 3.3 (demonstrations that pass an obstacle
on the left or on the right) and measures how often few-step sampling of a flow model puts the
action inside the obstacle, for the independent coupling and for two optimal-transport (OT)
couplings, with exact and with trained velocities. The report source is `paper/main.tex`; build it with `cd paper && latexmk -pdf main.tex`.

## Setup

The code runs on a CPU; no GPU is needed. Install [uv](https://docs.astral.sh/uv/), then run
from the repository root:

```
uv sync
```

This creates `.venv` with Python 3.12, NumPy, SciPy, PyTorch (CPU build) and Matplotlib at the
versions in `uv.lock`.

## One command per figure and table

Every command is run from the repository root. Each writes its numbers to `results/summary/`
(already committed, so the figure commands also work on their own) and records its arguments,
command line and git commit in `args.json` and `run_info.json` next to the numbers.

Times are wall-clock on a 16-core desktop CPU; each run uses one thread.

**Section 3 and Figure 1 (reproduction, exact velocities; under a minute).**

```
uv run python -m scripts.reproduce
uv run python -m scripts.exact_nfe --dim 1 --couplings independent population_ot --solvers euler heun --nfe-list 1 2 4 8 16 --seeds 0 1 2 3 4 --t-max 1
uv run python -m scripts.make_figures --figure 1
```

**The solver paragraph of Section 4 (exact velocity evaluated at min(t, 0.95); under a minute).**

```
uv run python -m scripts.exact_nfe --dim 1 --couplings independent --solvers euler heun --nfe-list 1 2 4 8 16 --seeds 0 1 2 3 4 --t-max 0.95 --out-dir results/summary/exact_nfe_t_max_0.95
```

**Figure 2 and Section 4 (60 trained runs; about 45 minutes with 11 workers).**

```
uv run python -m scripts.sweep --name main_1d --dim 1 --couplings independent population_ot minibatch_ot --ot-batch-sizes 256 --widths 32 64 128 256 --seeds 0 1 2 3 4 --solvers euler heun --nfe-list 1 2 4 8 16 32 64 128 --workers 11
uv run python -m scripts.make_figures --figure 2
```

**Figure 3 (the B ablation, 15 more runs; about 30 minutes with 4 workers; needs `main_1d` too).**

```
uv run python -m scripts.sweep --name batch_size_1d --dim 1 --couplings minibatch_ot --ot-batch-sizes 16 64 1024 --widths 128 --seeds 0 1 2 3 4 --solvers euler heun --nfe-list 1 2 4 8 16 32 64 128 --workers 4
uv run python -m scripts.make_figures --figure 3
```

**The sixteen-step chunk in Section 4 (10 runs; about 35 minutes with 6 workers).**

```
uv run python -m scripts.exact_nfe --dim 16 --couplings independent --solvers euler heun --nfe-list 1 2 4 8 16 --seeds 0 1 2 3 4 --t-max 1 --out-dir results/summary/exact_nfe_16d
uv run python -m scripts.sweep --name chunk_16d --dim 16 --couplings independent minibatch_ot --ot-batch-sizes 256 --widths 256 --seeds 0 1 2 3 4 --solvers euler heun --nfe-list 1 2 4 8 16 32 64 128 --workers 6
```

**The diagnostics in Section 4 (no training; needs the saved networks of `main_1d` in `runs/`; about a minute).**

```
uv run python -m scripts.diagnose --threads 8
```

Where the numbers in the report come from:

| Report | File in `results/summary/` |
|---|---|
| Section 3, Figure 1 | `reproduction/reproduction.json`, `exact_nfe/exact_nfe.csv` |
| Section 4, Figures 2 and 3 | `main_1d/main_1d.csv`, `batch_size_1d/batch_size_1d.csv` |
| Section 4, solver paragraph | `exact_nfe_t_max_0.95/exact_nfe.csv` (and the two files above) |
| Sixteen-step chunk | `exact_nfe_16d/exact_nfe.csv`, `chunk_16d/chunk_16d.csv` |
| Section 4, diagnostics (population OT at NFE 1024 and with an exact first step, minibatch OT prediction, Heun at t = 1) | `diagnostics/first_step.csv`, `diagnostics/minibatch_mean.csv`, `diagnostics/heun_t1.csv` |
| Section 4, fraction of positive noise draws (0.5037) | the evaluation noise of `scripts/evaluate.py` (`EVAL_SEED`, 10⁵ draws) |

Each sweep table has one row per run, solver and NFE; the training settings of every run are in
the `run_args.jsonl` next to it. The raw runs (weights and logs) are written to `runs/`, which
is not committed.

## Layout

| Path | What it holds |
|---|---|
| `fewstep_flow_modes/mixture.py` | the target of L24 Ex. 3.3, its exact velocity, the 1-D OT map and the exact OT velocity |
| `fewstep_flow_modes/couplings.py` | independent, population OT and minibatch OT pairing |
| `fewstep_flow_modes/model.py` | the velocity MLP and the flow matching training loop |
| `fewstep_flow_modes/sampling.py` | Euler and Heun on a uniform time grid |
| `fewstep_flow_modes/metrics.py` | obstacle-hit rate, mode balance, W1, mode-switch rate |
| `fewstep_flow_modes/runinfo.py` | saves the arguments, command and git commit of each run |
| `scripts/` | the commands above |
| `results/summary/` | every number in the report, with the settings that produced it |
| `paper/` | the report source |

## Conventions

Time runs from t = 0 (noise X0 ~ N(0, 1)) to t = 1 (data X1), and X_t = t X1 + (1 - t) X0,
as in Lectures 06, 11 and 24. NFE is the number of velocity evaluations per sample: Euler uses
one per step and Heun two, so Heun with NFE = n takes n/2 steps. The obstacle is |a| < 0.5.
