#!/usr/bin/env python3
"""Freeze complete alignment results, then start the bounded supervised pilot."""
import argparse
import json
from pathlib import Path

from configure_pocket_training import configure
from run_pocket_supervised import run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'pocket', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    report = configure(args.root, args.pocket, args.output, mode='pilot')
    print(json.dumps(report, indent=2), flush=True)
    run(args.pocket, args.output)
