"""Train one velocity MLP with flow matching under one coupling.

Writes model.pt (weights and the settings needed to rebuild the model), loss_history.json,
args.json and run_info.json into --out-dir.
Kept in the repository: every trained model in the report is made by this script.

Run from the repository root, for example:
  uv run python -m scripts.train --coupling population_ot --dim 1 --width 128 --seed 0 \
      --out-dir runs/example
"""

import argparse
import json
from pathlib import Path

import torch

from fewstep_flow_modes.couplings import COUPLINGS
from fewstep_flow_modes.model import VelocityMLP, train
from fewstep_flow_modes.runinfo import save_run_info

# Training settings shared by every coupling. They are not varied in the report.
DEPTH = 3
TRAIN_STEPS = 20_000
BATCH_SIZE = 1024
LEARNING_RATE = 1e-3


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coupling", choices=COUPLINGS, required=True, help="How noise and data are paired.")
    parser.add_argument("--dim", type=int, choices=(1, 16), required=True,
                        help="1 for the single action of L24 Ex. 3.3, 16 for an action chunk.")
    parser.add_argument("--width", type=int, required=True, help="Units in each hidden layer of the MLP.")
    parser.add_argument("--ot-batch-size", type=int, default=None,
                        help="B, the number of samples re-paired together. Required for minibatch_ot only.")
    parser.add_argument("--seed", type=int, required=True, help="Seed of the initial weights and the training data.")
    parser.add_argument("--depth", type=int, default=DEPTH, help="Number of hidden layers.")
    parser.add_argument("--train-steps", type=int, default=TRAIN_STEPS, help="Number of optimizer steps.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Pairs per optimizer step.")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Initial Adam learning rate (cosine decay to 0).")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads for PyTorch.")
    parser.add_argument("--out-dir", required=True, help="Output folder of this run.")
    args = parser.parse_args()
    if (args.coupling == "minibatch_ot") != (args.ot_batch_size is not None):
        parser.error("--ot-batch-size must be given for minibatch_ot and only for minibatch_ot.")
    save_run_info(args.out_dir, args)

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model = VelocityMLP(args.dim, args.width, args.depth)
    history = train(model, args.coupling, args.train_steps, args.batch_size, args.lr, args.seed,
                    ot_batch_size=args.ot_batch_size)

    out_dir = Path(args.out_dir)
    torch.save({"state_dict": model.state_dict(), "model_config": model.config,
                "coupling": args.coupling, "ot_batch_size": args.ot_batch_size, "seed": args.seed},
               out_dir / "model.pt")
    (out_dir / "loss_history.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    main()
