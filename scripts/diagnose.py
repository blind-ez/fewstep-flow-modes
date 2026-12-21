"""Diagnostics of the trained 1-D networks and of minibatch OT that explain the results (no training).

The script reads the saved networks in runs/main_1d (written by scripts.sweep --preset main_1d)
and writes four CSV files into --out-dir, together with args.json and run_info.json:
  first_step.csv      population OT: obstacle-hit rate at NFE 128 and 1024 (Euler), the rate when
                      only the first of the 128 steps uses the exact OT velocity, and the largest
                      |x0| of a noise draw that ends in the obstacle.
  minibatch_mean.csv  minibatch OT without a network: the exact conditional mean E[X1 | X0 = z]
                      of the pairing, estimated by Monte Carlo, and the NFE-1 Euler hit rate it
                      predicts (one Euler step from t = 0 sends z to E[X1 | X0 = z]).
  heun_t1.csv         independent coupling: the trained velocity at t = 0.95 and t = 1 at points
                      inside the obstacle, next to the exact velocity.
Kept in the repository: it produces the diagnostic numbers of Section 4 of the report.

Only noise draws with |x0| < --z-max are integrated for first_step.csv, because every hit
starts near 0; the script stops if a hit starts closer than --z-max / 2 to that bound.

Run from the repository root:
  uv run python -m scripts.diagnose
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr

from fewstep_flow_modes.couplings import make_pairs
from fewstep_flow_modes.mixture import ExactOTVelocity, exact_velocity
from fewstep_flow_modes.model import VelocityMLP
from fewstep_flow_modes.runinfo import save_run_info
from fewstep_flow_modes.sampling import integrate
from scripts.evaluate import EVAL_SEED

OBSTACLE = 0.5


def load_velocity(run_dir):
    checkpoint = torch.load(Path(run_dir) / "model.pt", weights_only=False)
    config = checkpoint["model_config"]
    model = VelocityMLP(config["dim"], config["width"], config["depth"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model.as_velocity()


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path}")


def first_step(args, x0_all):
    x0 = x0_all[np.abs(x0_all[:, 0]) < args.z_max]
    exact_ot = ExactOTVelocity()
    rows = []
    for width in args.widths:
        for seed in args.seeds:
            velocity = load_velocity(Path(args.runs_dir) / f"population_ot_w{width}_s{seed}")
            a = integrate(velocity, x0, 128, "euler")
            hit = np.abs(a[:, 0]) < OBSTACLE
            largest_z = float(np.abs(x0[hit, 0]).max()) if hit.any() else 0.0
            if largest_z > args.z_max / 2:
                raise SystemExit(f"A hit starts at |x0| = {largest_z}; raise --z-max.")
            hits_1024 = int((np.abs(integrate(velocity, x0, 1024, "euler")[:, 0]) < OBSTACLE).sum())
            x = x0 + exact_ot(x0, 0.0) / 128
            for k in range(1, 128):
                x = x + velocity(x, k / 128) / 128
            hits_exact_first = int((np.abs(x[:, 0]) < OBSTACLE).sum())
            n = len(x0_all)
            rows.append({
                "width": width, "seed": seed,
                "hit_rate_nfe128": hit.sum() / n,
                "hit_rate_nfe1024": hits_1024 / n,
                "hit_rate_nfe128_exact_first_step": hits_exact_first / n,
                "largest_abs_x0_of_hit_nfe128": largest_z,
            })
            print(rows[-1], flush=True)
    write_csv(Path(args.out_dir) / "first_step.csv", rows)


def minibatch_mean(args):
    rng = np.random.default_rng(args.mc_seed)
    edges = np.linspace(-0.6, 0.6, 481)
    centers = 0.5 * (edges[1:] + edges[:-1])
    rows = []
    for batch_size in args.ot_batch_sizes:
        sums = np.zeros(len(centers))
        counts = np.zeros(len(centers))
        for _ in range(args.mc_groups):
            x0, x1 = make_pairs("minibatch_ot", batch_size * 256, 1, rng, batch_size)
            index = np.digitize(x0[:, 0], edges) - 1
            ok = (index >= 0) & (index < len(centers))
            np.add.at(sums, index[ok], x1[ok, 0])
            np.add.at(counts, index[ok], 1)
        mean = sums / np.maximum(counts, 1)
        z_inside = float(np.abs(centers[np.abs(mean) < OBSTACLE]).max())
        rows.append({
            "ot_batch_size": batch_size,
            "largest_abs_z_with_mean_in_obstacle": z_inside,
            "predicted_hit_rate_nfe1": 2 * ndtr(z_inside) - 1,
        })
        print(rows[-1], flush=True)
    write_csv(Path(args.out_dir) / "minibatch_mean.csv", rows)


def heun_t1(args):
    xs = np.array(args.x_list, dtype=float)[:, None]
    rows = []
    for t in (0.95, 1.0):
        rows.append({"model": "exact", "t": t, **{f"v_at_x{x}": float(v) for x, v in zip(args.x_list, exact_velocity(xs, t)[:, 0])}})
    for width in args.widths_independent:
        for seed in args.seeds:
            velocity = load_velocity(Path(args.runs_dir) / f"independent_w{width}_s{seed}")
            for t in (0.95, 1.0):
                rows.append({"model": f"independent_w{width}_s{seed}", "t": t,
                             **{f"v_at_x{x}": float(v) for x, v in zip(args.x_list, velocity(xs, t)[:, 0])}})
    write_csv(Path(args.out_dir) / "heun_t1.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-dir", default="runs/main_1d", help="Folder of the saved main_1d networks.")
    parser.add_argument("--widths", nargs="+", type=int, default=[128, 256], help="Population OT widths to diagnose.")
    parser.add_argument("--widths-independent", nargs="+", type=int, default=[32, 64, 128, 256],
                        help="Independent-coupling widths whose velocity at t near 1 is read.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4], help="Training seeds.")
    parser.add_argument("--n-samples", type=int, default=100_000, help="Evaluation noise draws (as in scripts.evaluate).")
    parser.add_argument("--z-max", type=float, default=0.1, help="Integrate only noise draws with |x0| below this.")
    parser.add_argument("--ot-batch-sizes", nargs="+", type=int, default=[16, 64, 256, 1024],
                        help="Minibatch OT group sizes for minibatch_mean.csv.")
    parser.add_argument("--mc-groups", type=int, default=400, help="Monte Carlo draws of 256 groups per group size.")
    parser.add_argument("--mc-seed", type=int, default=0, help="Seed of the Monte Carlo pairing.")
    parser.add_argument("--x-list", nargs="+", type=float, default=[0.05, 0.1, 0.2, 0.3, 0.4],
                        help="Points inside the obstacle where heun_t1.csv reads the velocity.")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for torch.")
    parser.add_argument("--out-dir", default="results/summary/diagnostics", help="Output folder.")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    save_run_info(args.out_dir, args)

    x0_all = np.random.default_rng(EVAL_SEED).standard_normal((args.n_samples, 1))
    minibatch_mean(args)
    heun_t1(args)
    first_step(args, x0_all)


if __name__ == "__main__":
    main()
