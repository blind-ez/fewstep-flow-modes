"""Train and evaluate a grid of runs in parallel, then collect the results into one table.

Each run is scripts.train followed by scripts.evaluate, in its own folder under
<runs-root>/<name>/. The collected table is <summary-root>/<name>/<name>.csv, and the training
arguments of every run are in <summary-root>/<name>/run_args.jsonl.
Kept in the repository: the README gives one sweep command per figure.

Run from the repository root, for example:
  uv run python -m scripts.sweep --name main_1d --dim 1 \
      --couplings independent population_ot minibatch_ot --ot-batch-sizes 256 \
      --widths 32 64 128 256 --seeds 0 1 2 3 4 \
      --solvers euler heun --nfe-list 1 2 4 8 16 32 64 128
"""

import argparse
import concurrent.futures
import csv
import json
import subprocess
import sys
from pathlib import Path

from fewstep_flow_modes.couplings import COUPLINGS
from fewstep_flow_modes.runinfo import save_run_info
from fewstep_flow_modes.sampling import SOLVERS


def run_name(coupling, ot_batch_size, width, seed):
    batch_part = f"_B{ot_batch_size}" if ot_batch_size is not None else ""
    return f"{coupling}{batch_part}_w{width}_s{seed}"


def run_one(job, args):
    """Train (unless a finished model exists) and evaluate one run. Returns the run folder."""
    run_dir = Path(args.runs_root) / args.name / run_name(*job)
    coupling, ot_batch_size, width, seed = job
    train_args = ["--coupling", coupling, "--dim", str(args.dim), "--width", str(width), "--seed", str(seed)]
    if ot_batch_size is not None:
        train_args += ["--ot-batch-size", str(ot_batch_size)]

    saved = run_dir / "args.json"
    if saved.exists():
        previous = json.loads(saved.read_text())
        wanted = {"coupling": coupling, "dim": args.dim, "width": width, "seed": seed, "ot_batch_size": ot_batch_size}
        different = {key: (previous.get(key), value) for key, value in wanted.items() if previous.get(key) != value}
        if different:
            raise RuntimeError(f"{run_dir} was made with other settings: {different}")

    if not (run_dir / "model.pt").exists():
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / "train.log").open("w") as log:
            subprocess.run([sys.executable, "-m", "scripts.train", *train_args, "--out-dir", str(run_dir)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    eval_args = ["--run-dir", str(run_dir), "--solvers", *args.solvers, "--nfe-list", *map(str, args.nfe_list)]
    with (run_dir / "eval.log").open("w") as log:
        subprocess.run([sys.executable, "-m", "scripts.evaluate", *eval_args],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    return run_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="Name of this sweep; also the name of its folders.")
    parser.add_argument("--dim", type=int, choices=(1, 16), required=True, help="Action dimension.")
    parser.add_argument("--couplings", nargs="+", choices=COUPLINGS, required=True, help="Couplings to train.")
    parser.add_argument("--ot-batch-sizes", nargs="+", type=int, default=None,
                        help="Values of B for minibatch_ot. Required when minibatch_ot is in --couplings.")
    parser.add_argument("--widths", nargs="+", type=int, required=True, help="MLP widths.")
    parser.add_argument("--seeds", nargs="+", type=int, required=True, help="Training seeds.")
    parser.add_argument("--solvers", nargs="+", choices=SOLVERS, required=True, help="Solvers for evaluation.")
    parser.add_argument("--nfe-list", nargs="+", type=int, required=True, help="NFE values for evaluation.")
    parser.add_argument("--workers", type=int, default=14, help="Runs executed at the same time (one CPU thread each).")
    parser.add_argument("--runs-root", default="runs", help="Folder for the raw runs (not committed).")
    parser.add_argument("--summary-root", default="results/summary", help="Folder for the collected tables.")
    args = parser.parse_args()
    if ("minibatch_ot" in args.couplings) != (args.ot_batch_sizes is not None):
        parser.error("--ot-batch-sizes must be given exactly when minibatch_ot is in --couplings.")
    summary_dir = Path(args.summary_root) / args.name
    save_run_info(summary_dir, args)

    jobs = []
    for coupling in args.couplings:
        batch_sizes = args.ot_batch_sizes if coupling == "minibatch_ot" else [None]
        for ot_batch_size in batch_sizes:
            for width in args.widths:
                for seed in args.seeds:
                    jobs.append((coupling, ot_batch_size, width, seed))
    print(f"{len(jobs)} runs, {args.workers} at a time", flush=True)

    run_dirs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, job, args): job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            run_dirs.append(future.result())
            print(f"done {len(run_dirs)}/{len(jobs)}: {run_dirs[-1].name}", flush=True)

    rows, run_args = [], []
    for run_dir in sorted(run_dirs):
        with (run_dir / "eval.csv").open() as handle:
            rows.extend(csv.DictReader(handle))
        run_args.append({"run": run_dir.name, **json.loads((run_dir / "args.json").read_text())})
    with (summary_dir / f"{args.name}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (summary_dir / "run_args.jsonl").write_text("".join(json.dumps(item) + "\n" for item in run_args))
    print(f"Wrote {summary_dir / (args.name + '.csv')}")


if __name__ == "__main__":
    main()
