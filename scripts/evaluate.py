"""Sample a trained model with Euler and Heun at several NFE and measure the generated actions.

All models are evaluated on the same noise samples (--eval-seed), so differences between
models are not due to different noise. Writes eval.csv into --run-dir.
Kept in the repository: every number about trained models in the report comes from here.

Run from the repository root, for example:
  uv run python -m scripts.evaluate --run-dir runs/example --solvers euler heun --nfe-list 1 2 4 8 16 64
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from fewstep_flow_modes.metrics import mode_balance, mode_switch_rate, obstacle_hit_rate, w1_to_mixture
from fewstep_flow_modes.model import VelocityMLP
from fewstep_flow_modes.sampling import SOLVERS, integrate

EVAL_SEED = 12345


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", required=True, help="Folder of a run made by scripts.train.")
    parser.add_argument("--solvers", nargs="+", choices=SOLVERS, required=True, help="Solvers to use.")
    parser.add_argument("--nfe-list", nargs="+", type=int, required=True,
                        help="Numbers of velocity evaluations. Heun is skipped for odd values.")
    parser.add_argument("--n-samples", type=int, default=100_000, help="Number of generated samples.")
    parser.add_argument("--eval-seed", type=int, default=EVAL_SEED, help="Seed of the noise samples.")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads for PyTorch.")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    run_dir = Path(args.run_dir)
    checkpoint = torch.load(run_dir / "model.pt", weights_only=False)
    config = checkpoint["model_config"]
    model = VelocityMLP(config["dim"], config["width"], config["depth"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    velocity = model.as_velocity()

    x0 = np.random.default_rng(args.eval_seed).standard_normal((args.n_samples, config["dim"]))
    rows = []
    for solver in args.solvers:
        for nfe in args.nfe_list:
            if solver == "heun" and nfe % 2 != 0:
                continue
            a = integrate(velocity, x0, nfe, solver)
            rows.append({
                "coupling": checkpoint["coupling"],
                "dim": config["dim"],
                "width": config["width"],
                "depth": config["depth"],
                "ot_batch_size": checkpoint["ot_batch_size"] or "",
                "seed": checkpoint["seed"],
                "solver": solver,
                "nfe": nfe,
                "obstacle_hit_rate": obstacle_hit_rate(a),
                "mode_balance": mode_balance(a),
                "w1": w1_to_mixture(a) if config["dim"] == 1 else "",
                "mode_switch_rate": mode_switch_rate(a) if config["dim"] > 1 else "",
            })
            print(rows[-1], flush=True)

    with (run_dir / "eval.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
