"""Obstacle-hit rate, mode balance and W1 against NFE with exact velocities (no network).

For the independent coupling the velocity is the exact velocity of L24 slide 18; for the
population OT coupling it is the exact OT velocity. Any error here comes from the solver alone.
The script writes exact_nfe.csv into --out-dir, together with args.json and run_info.json.
Kept in the repository: it produces the exact-velocity results of the report.

With --t-max below 1 the velocity is evaluated at min(t, t_max), which tests how much the
velocity near t = 1 matters for each solver.

Run from the repository root, for example:
  uv run python -m scripts.exact_nfe --dim 1 --couplings independent population_ot \
      --solvers euler heun --nfe-list 1 2 4 8 16 --seeds 0 1 2 3 4 --t-max 1
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from fewstep_flow_modes.metrics import mode_balance, mode_switch_rate, obstacle_hit_rate, w1_to_mixture
from fewstep_flow_modes.mixture import ExactOTVelocity, exact_velocity
from fewstep_flow_modes.runinfo import save_run_info
from fewstep_flow_modes.sampling import SOLVERS, integrate

EXACT_COUPLINGS = ("independent", "population_ot")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dim", type=int, choices=(1, 16), required=True,
                        help="1 for the single action of L24 Ex. 3.3, 16 for an action chunk.")
    parser.add_argument("--couplings", nargs="+", choices=EXACT_COUPLINGS, required=True,
                        help="Couplings whose exact velocity is integrated. population_ot needs --dim 1.")
    parser.add_argument("--solvers", nargs="+", choices=SOLVERS, required=True, help="Solvers to compare.")
    parser.add_argument("--nfe-list", nargs="+", type=int, required=True,
                        help="Numbers of velocity evaluations. Heun is skipped for odd values.")
    parser.add_argument("--seeds", nargs="+", type=int, required=True, help="Seeds of the noise samples.")
    parser.add_argument("--t-max", type=float, required=True,
                        help="Evaluate the velocity at min(t, t_max). 1 leaves it unchanged; a value below 1 "
                             "replaces the velocity near t = 1, which only Heun's last correction reads at small NFE.")
    parser.add_argument("--n-samples", type=int, default=200_000, help="Samples per seed.")
    parser.add_argument("--out-dir", default="results/summary/exact_nfe", help="Output folder.")
    args = parser.parse_args()
    if "population_ot" in args.couplings and args.dim != 1:
        parser.error("population_ot has an exact velocity for --dim 1 only.")
    save_run_info(args.out_dir, args)

    velocities = {"independent": exact_velocity}
    if "population_ot" in args.couplings:
        velocities["population_ot"] = ExactOTVelocity()

    rows = []
    for seed in args.seeds:
        x0 = np.random.default_rng(seed).standard_normal((args.n_samples, args.dim))
        for coupling in args.couplings:
            for solver in args.solvers:
                for nfe in args.nfe_list:
                    if solver == "heun" and nfe % 2 != 0:
                        continue
                    base = velocities[coupling]
                    a = integrate(lambda x, t: base(x, min(t, args.t_max)), x0, nfe, solver)
                    row = {
                        "coupling": coupling,
                        "dim": args.dim,
                        "t_max": args.t_max,
                        "solver": solver,
                        "nfe": nfe,
                        "seed": seed,
                        "obstacle_hit_rate": obstacle_hit_rate(a),
                        "mode_balance": mode_balance(a),
                        "w1": w1_to_mixture(a) if args.dim == 1 else "",
                        "mode_switch_rate": mode_switch_rate(a) if args.dim > 1 else "",
                    }
                    rows.append(row)
                    print(row)

    out_path = Path(args.out_dir) / "exact_nfe.csv"
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
