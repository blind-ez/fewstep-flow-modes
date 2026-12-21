"""Record how each run was made: its arguments, its command and the code version.

Every script calls save_run_info at the start. It prints all arguments (defaults included) and
writes two files to the output folder: args.json with the arguments, and run_info.json with the
command, the git commit, the list of uncommitted changes and their diff, and package versions.
"""

import datetime
import json
import platform
import subprocess
import sys
from pathlib import Path


def _git(*args):
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def save_run_info(out_dir, args):
    """Print the arguments and write args.json and run_info.json into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arguments = vars(args)
    print("Arguments:")
    for name, value in arguments.items():
        print(f"  {name} = {value}")

    import numpy
    import scipy

    versions = {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__}
    try:
        import torch

        versions["torch"] = torch.__version__
    except ImportError:
        pass

    status = _git("status", "--porcelain")
    info = {
        "command": [sys.executable, *sys.argv],
        "started": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": platform.node(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_uncommitted": status.splitlines() if status else [],
        "git_diff": _git("diff", "HEAD") or "",
        "versions": versions,
    }
    (out_dir / "args.json").write_text(json.dumps(arguments, indent=2) + "\n")
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
