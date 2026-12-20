"""Command line.

    plantmore process <ortho.tif> --name 2022-05 --out results/awba [--res 0.1]
    plantmore boundary results/awba --out results/awba/site_boundary.geojson
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="plantmore")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("process", help="process one orthomosaic")
    p.add_argument("src")
    p.add_argument("--name", required=True, help="flight label, e.g. 2022-05")
    p.add_argument("--out", required=True, help="results folder for the site")
    p.add_argument("--res", type=float, default=0.10, help="working resolution in metres")
    p.add_argument("--display-res", type=float, default=0.25)
    p.add_argument("--app-res", type=float, default=0.5, help="resolution of app layers in metres")
    p.add_argument("--write-rgb", action="store_true", help="also write rgb_work.tif at the working resolution")

    t = sub.add_parser("trees", help="detect tree crowns on a tiled RGB GeoTIFF (10 cm)")
    t.add_argument("rgb")
    t.add_argument("--out", required=True, help="output CSV")
    t.add_argument("--min-score", type=float, default=0.1)

    b = sub.add_parser("boundary", help="area covered by every processed flight")
    b.add_argument("results")
    b.add_argument("--out", required=True)

    sd = sub.add_parser("seedlings", help="detect young trees and seedlings on the original orthomosaic")
    sd.add_argument("src")
    sd.add_argument("--out", required=True, help="output CSV")
    sd.add_argument("--res", type=float, default=0.03, help="working resolution in metres")

    s2 = sub.add_parser("s2", help="update the Sentinel-2 NDVI series for a site")
    s2.add_argument("--boundary", required=True)
    s2.add_argument("--out", required=True, help="CSV path")
    s2.add_argument("--start", default="2019-01-01", help="first date when the CSV does not exist yet")
    s2.add_argument("--end", default=None)

    sm = sub.add_parser("s2-maps", help="Sentinel-2 NDVI map at each drone flight date")
    sm.add_argument("results", help="results folder of one site")
    sm.add_argument("--days", type=int, default=45)
    sm.add_argument("--redo", action="store_true")
    sm.add_argument("--pending", action="store_true", help="only print the months still to make, newest first")
    sm.add_argument("--extra", nargs="*", default=None,
                    help="extra months (YYYY-MM) without a flight; default: satellite_dates in sites/<name>/site.yaml")

    rp = sub.add_parser("reproject", help="convert a latitude/longitude orthomosaic to UTM in place")
    rp.add_argument("src")

    el = sub.add_parser("elevation", help="describe a drone elevation model (DEM/DSM/DTM) on a site's grid")
    el.add_argument("dem")
    el.add_argument("results", help="results folder of one site")
    el.add_argument("--flight", default=None, help="flight whose green cover is used (default: latest)")

    ch = sub.add_parser("chm", help="Meta/WRI 1 m canopy height and tree tops for a site")
    ch.add_argument("results", help="results folder of one site")
    ch.add_argument("--redo", action="store_true")

    rf = sub.add_parser("rf-maps", help="Random Forest vegetation / no vegetation / water map for each labelled flight")
    rf.add_argument("results", help="results folder of one site")
    rf.add_argument("accuracy", help="accuracy folder of the site (labels_with_map_class.csv, strata_areas.csv)")
    rf.add_argument("--no-accuracy", action="store_true", help="skip the cross-validated accuracy table")

    args = ap.parse_args(argv)
    if args.cmd == "process":
        from .process import export_app_layers, process_flight

        s = process_flight(args.src, args.out, args.name, res=args.res, display_res=args.display_res,
                           write_rgb=args.write_rgb)
        export_app_layers(Path(args.out) / args.name, res=args.app_res)
        print(json.dumps(s, indent=2))
    elif args.cmd == "trees":
        from .trees import detect_trees

        t = detect_trees(args.rgb, args.out, min_score=args.min_score)
        print(json.dumps({"crowns": len(t), "score_ge_0.3": int((t["score"] >= 0.3).sum()), "out": args.out}))
    elif args.cmd == "seedlings":
        from .seedlings import detect_seedlings

        t = detect_seedlings(args.src, args.out, res=args.res)
        print(json.dumps({"young_plants": len(t), "out": args.out}))
    elif args.cmd == "boundary":
        from .process import common_boundary

        fps = sorted(Path(args.results).glob("*/footprint.geojson"))
        if not fps:
            raise SystemExit(f"no footprints under {args.results}")
        area = common_boundary(fps, args.out)
        print(json.dumps({"flights": len(fps), "common_area_ha": round(area, 4), "out": args.out}))
    elif args.cmd == "s2":
        import geopandas as gpd

        from .s2 import update_csv

        df = update_csv(gpd.read_file(args.boundary), args.out, default_start=args.start, end=args.end)
        print(json.dumps({"dates": len(df), "out": args.out}))
    elif args.cmd == "s2-maps":
        from .s2 import update_flight_maps

        extra = args.extra
        if extra is None:
            import yaml

            from .s2 import satellite_months

            cfg = Path("sites") / Path(args.results).name / "site.yaml"
            flights = sorted(p.name for p in Path(args.results).glob("*") if (p / "summary.json").exists())
            extra = satellite_months(yaml.safe_load(cfg.read_text()) or {}, flights) if cfg.exists() else []
        if args.pending:
            from .s2 import pending_months

            print(" ".join(pending_months(args.results, extra)))
            return
        print(json.dumps({"maps": update_flight_maps(args.results, days=args.days, redo=args.redo, extra=extra)}))
    elif args.cmd == "reproject":
        import os

        from .process import to_projected

        tmp = args.src + ".utm.tif"
        crs = to_projected(args.src, tmp)
        if crs:
            os.replace(tmp, args.src)
        print(json.dumps({"reprojected_to": crs}))
    elif args.cmd == "elevation":
        from .elevation import canopy, inspect

        info = inspect(args.dem, args.results, args.flight)
        if str(info.get("kind", "")).startswith("surface"):
            canopy(args.dem, args.results)
    elif args.cmd == "chm":
        from .chm import build

        print(json.dumps({"written": build(args.results, redo=args.redo)}))
    elif args.cmd == "rf-maps":
        import pandas as pd

        from . import rf as RF

        acc = Path(args.accuracy)
        print(json.dumps(RF.rf_maps(args.results, acc / "labels_with_map_class.csv")))
        if not args.no_accuracy:
            sa = pd.read_csv(acc / "strata_areas.csv")
            areas = {str(f): dict(zip(g["Class"], g["Map area (ha)"])) for f, g in sa.groupby("Flight")}
            t = RF.cross_validate(args.results, acc / "labels_with_map_class.csv", areas)
            t.to_csv(acc / "accuracy_results.csv", index=False)
            print(t.to_string(index=False))


if __name__ == "__main__":
    main()
