"""Retain S010's measured prefix-commit path; ordinary writes use stock."""
import argparse
from pathlib import Path

from serving import build_candidates as build
from serving.build_s010 import WORKER, updates as broad_updates


def updates():
    files = broad_updates()
    files[WORKER] = build.replace_once(files[WORKER],
        '        """Admit only the plain BF16 physical NHD write contract."""\n',
        '        """Fuse prefix commits only; ordinary prefill retains stock writers."""\n'
        '        if cache_loc_2d is None:\n'
        '            return None\n')
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    build.SOURCE = args.source
    build.export("S010b-prefix-kv-store", "draft_kv_prefix", updates())


if __name__ == "__main__":
    main()
