"""Launch independent DPO runs from configs, in separate sequential processes."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

from .training.train_dpo import arguments as training_arguments


def commands(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", nargs="+", type=Path, required=True,
                        help="one or more run configs, each with its own model/dataset/sampler/output")
    parser.add_argument("--data-dir", help="optional prepared-data path override")
    parser.add_argument("--model-revision", help="override the model and tokenizer revision for all runs")
    parser.add_argument("--steps", type=int, help="optional stop step; retains each config's horizon")
    parser.add_argument("--resume", type=Path, help="checkpoint directory, for a single config only")
    parser.add_argument("--dry-run", action="store_true", help="print launch commands without training")
    args = parser.parse_args(argv)
    if args.resume and len(args.config) != 1:
        parser.error("--resume requires exactly one run config")
    overrides = []
    if args.data_dir is not None:
        overrides.extend(["--data-dir", args.data_dir])
    if args.model_revision is not None:
        overrides.extend(["--model-revision", args.model_revision])
    if args.steps is not None:
        overrides.extend(["--steps", str(args.steps)])
    if args.resume:
        overrides.extend(["--resume", str(args.resume)])
    result = []
    for path in args.config:
        flags = ["--config", str(path), *overrides]
        config, _ = training_arguments(flags)
        result.append(([sys.executable, "-m", "src.training.train_dpo", *flags], config))
    destinations = [Path(config.output_dir).resolve() for _, config in result]
    if len(set(destinations)) != len(destinations):
        parser.error("run configs must use distinct output directories")
    return args, result


def main(argv=None):
    args, runs = commands(argv)
    for command, _ in runs:
        print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    # Check every destination before launching the first run.
    if not args.resume:
        for _, config in runs:
            if Path(config.output_dir).exists():
                raise FileExistsError(config.output_dir)
    for command, _ in runs:
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
