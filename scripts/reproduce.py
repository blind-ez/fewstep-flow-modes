"""Reproduce Lecture 24, Example 3.3 and its Fig. 3, and the one-step collapse of Lecture 06, Example 3.1.

The exact velocity of L24 slide 18 is used, so no network is involved. The script writes
reproduction.json (the numbers in the report) and reproduction_hist.npz (histograms for
Figure 1) into --out-dir, together with args.json and run_info.json.
Kept in the repository: it produces the reproduction section of the report.

Run from the repository root:  uv run python -m scripts.reproduce
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from fewstep_flow_modes.metrics import mode_balance, obstacle_hit_rate, w1_to_mixture
from fewstep_flow_modes.mixture import (
    MODE_CENTER,
    MODE_STD,
    OBSTACLE_HALF_WIDTH,
    exact_velocity,
    obstacle_mass,
)
from fewstep_flow_modes.runinfo import save_run_info
from fewstep_flow_modes.sampling import SOLVERS, integrate

# Histogram bins for Figure 1, wide enough to hold both modes.
HIST_EDGES = np.linspace(-1.75, 1.75, 141)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-samples", type=int, default=200_000,
                        help="Number of samples. L24 Fig. 3 uses 2 x 10^5.")
    parser.add_argument("--nfe", type=int, default=400,
                        help="Velocity evaluations of the reference flow. 400 = 200 Heun steps, as in L24 Fig. 3.")
    parser.add_argument("--solver", choices=SOLVERS, default="heun",
                        help="Solver of the reference flow. L24 Fig. 3 uses Heun.")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the noise samples.")
    parser.add_argument("--out-dir", default="results/summary/reproduction", help="Output folder.")
    args = parser.parse_args()
    save_run_info(args.out_dir, args)

    rng = np.random.default_rng(args.seed)
    x0 = rng.standard_normal((args.n_samples, 1))

    # The obstacle mass of the data, once with the formula printed on L24 slide 18 and once
    # from the CDF of the mixture. The two must agree.
    slide_formula = float(ndtr((OBSTACLE_HALF_WIDTH - MODE_CENTER) / MODE_STD)
                          - ndtr((-OBSTACLE_HALF_WIDTH - MODE_CENTER) / MODE_STD))

    reference = integrate(exact_velocity, x0, args.nfe, args.solver)
    one_step = integrate(exact_velocity, x0, 1, "euler")

    inside = np.abs(reference[:, 0]) < OBSTACLE_HALF_WIDTH
    results = {
        "obstacle_mass_slide_formula": slide_formula,
        "obstacle_mass_from_cdf": obstacle_mass(),
        "reference_flow": {
            "solver": args.solver,
            "nfe": args.nfe,
            "n_samples": args.n_samples,
            "mode_balance": mode_balance(reference),
            "obstacle_hit_rate": obstacle_hit_rate(reference),
            "samples_in_obstacle": int(inside.sum()),
            "min_abs_a": float(np.abs(reference).min()),
            "w1": w1_to_mixture(reference),
        },
        "one_euler_step": {
            "max_abs_a": float(np.abs(one_step).max()),
            "mean_a": float(one_step.mean()),
            "obstacle_hit_rate": obstacle_hit_rate(one_step),
            "w1": w1_to_mixture(one_step),
        },
    }
    print(json.dumps(results, indent=2))

    out_dir = Path(args.out_dir)
    (out_dir / "reproduction.json").write_text(json.dumps(results, indent=2) + "\n")
    np.savez(
        out_dir / "reproduction_hist.npz",
        edges=HIST_EDGES,
        reference=np.histogram(reference[:, 0], bins=HIST_EDGES)[0],
        one_step=np.histogram(one_step[:, 0], bins=HIST_EDGES)[0],
    )


if __name__ == "__main__":
    main()
