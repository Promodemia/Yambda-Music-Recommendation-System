"""Windows entry point. Release Spark and native memory between stages."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def plan(args):
    parser = argparse.ArgumentParser(
        description="Yambda 50M: default runs all local models"
    )
    modes = parser.add_mutually_exclusive_group()
    for name in ("all", "base", "ranking", "hybrid", "notebook", "test"):
        modes.add_argument("--" + name, dest="mode", action="store_const", const=name)
    modes.add_argument("--smoke-rows", type=int)
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument("--minio", action="store_true")
    storage.add_argument("--skip-upload", action="store_true")
    opts = parser.parse_args(args)
    if opts.mode in ("test", "notebook", "ranking", "hybrid") and opts.minio:
        parser.error("--minio requires the Spark stage")
    if opts.mode == "test":
        return [["-m", "pytest", "tests", "-q"]]
    if opts.mode == "notebook":
        return [["-m", "jupyterlab", "notebook.ipynb"]]
    base = ["main.py"] + (["--minio"] if opts.minio else [])
    if opts.smoke_rows is not None:
        if opts.smoke_rows <= 0:
            parser.error("Row count must be positive")
        return [base + ["--smoke-rows", str(opts.smoke_rows)]]
    if opts.mode in ("ranking", "hybrid"):
        return [["tune.py" if opts.mode == "ranking" else "hybrid.py"]]
    if opts.mode == "base" or (opts.minio and not opts.mode):
        return [base]
    return [base, ["tune.py"], ["hybrid.py"], ["summary.py"]]


def run(steps, runner=subprocess.run):
    """Run steps in order and stop at the first non-zero exit code."""
    for step in steps:
        print("Running:", *step, flush=True)
        status = runner(
            [sys.executable, "-u", *step], cwd=ROOT, check=False
        ).returncode
        if status:
            return status
    return 0


if __name__ == "__main__":
    sys.exit(run(plan(sys.argv[1:])))
