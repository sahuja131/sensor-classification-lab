"""Command-line entry point."""
import argparse
import json
from pathlib import Path

from .experiment import run


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline synthetic sensor classification")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=17)
    parser.add_argument("--devices", type=int, default=32)
    parser.add_argument("--windows-per-class", type=int, default=14)
    parser.add_argument("--missing-rate", type=float, default=0.04)
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args(argv)
    try:
        result = run(args.seed, args.split_seed, args.devices, args.windows_per_class,
                     args.missing_rate)
    except ValueError as exc:
        parser.error(str(exc))
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
