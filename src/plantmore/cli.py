"""Command line: plantmore run --site config/awba.yaml [--dry-run]"""

from __future__ import annotations

import argparse
import json

from .pipeline import run_site


def main(argv=None):
    ap = argparse.ArgumentParser(prog="plantmore")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="process new flights for a site")
    r.add_argument("--site", required=True, help="site config yaml")
    r.add_argument("--dry-run", action="store_true", help="show what would run")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        print(json.dumps(run_site(args.site, dry_run=args.dry_run), indent=2))


if __name__ == "__main__":
    main()
