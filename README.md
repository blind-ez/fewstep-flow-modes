# When Does a Few-Step Flow Policy Average Two Modes?

Code for a mini-project report in 430.758 Topics in Signal Processing (Generative Diffusion
Models), Fall 2026. It reproduces Lecture 24, Example 3.3 (demonstrations that pass an obstacle
on the left or on the right) and measures how often few-step sampling of a flow model puts the
action inside the obstacle, for the independent coupling and for two optimal-transport (OT)
couplings, with exact and with trained velocities. The report is `paper/main.pdf`.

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

COMMANDS_PLACEHOLDER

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
