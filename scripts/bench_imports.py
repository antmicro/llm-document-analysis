#!/bin/env python3
"""Benchmark module imports."""
import argparse
import importlib
import statistics
import subprocess
import sys
import timeit
from pathlib import Path


def import_all():
    """
    Import all modules from 'llm_document_analysis' directory.
    """
    top_mod = "llm_document_analysis"
    proj_dir = Path(top_mod).resolve()

    exclude = ["tests", "__main__.py", "layoutanalyzer"]
    exclude = [proj_dir / x for x in exclude]

    mod_names = []

    for path in proj_dir.glob("**/*.py"):
        if any((path.is_relative_to(x) for x in exclude)):
            continue

        parts = path.relative_to(proj_dir).parts

        base_name = parts[-1].rpartition(".py")[0]
        name = ".".join([top_mod, *parts[:-1], base_name])
        mod_names.append(name)

    for name in mod_names:
        importlib.import_module(name)


def subprocess_import_all():
    """
    Import all modules from 'llm_document_analysis' directory in a subprocess.
    """
    r = subprocess.run(
        [sys.argv[0], "-m", "10", "-n", "1"], capture_output=True
    )
    return float(r.stdout)


def get_parser():
    """Create parser."""
    parser = argparse.ArgumentParser("bench_imports")
    parser.add_argument(
        "-m",
        dest="max",
        action="store",
        type=float,
        default=10,
        help="Maximum allowed time in seconds.",
    )
    parser.add_argument(
        "-n",
        dest="count",
        action="store",
        type=int,
        default=1,
        help="Number of tests.",
    )
    return parser


if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()
    if args.count == 1:
        time = timeit.timeit(
            "import_all()", setup="from __main__ import import_all", number=1
        )
    else:
        time = statistics.median(
            [subprocess_import_all() for _ in range(args.count)]
        )

    print(time)
    if time > args.max:
        exit(1)
    exit(0)
