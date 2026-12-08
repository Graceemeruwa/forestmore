"""Per-zone silvicultural summary."""

from __future__ import annotations


def zone_summary(zones, trees=None, cover_by_zone=None, target_per_ha=None):
    """Stems/ha, cover %, density vs target for each zone.

    zones: GeoDataFrame with a `zone` column, projected in metres.
    trees: GeoDataFrame of tree points or crowns (optional).
    cover_by_zone: dict zone -> cover % (optional).
    """
    import geopandas as gpd

    out = zones[["zone", "geometry"]].copy()
    out["area_ha"] = out.geometry.area / 10_000
    if trees is not None and len(trees):
        pts = trees.copy()
        pts["geometry"] = pts.geometry.centroid
        joined = gpd.sjoin(pts, out[["zone", "geometry"]], predicate="within")
        counts = joined.groupby("zone").size()
        out["trees"] = out["zone"].map(counts).fillna(0).astype(int)
        out["stems_per_ha"] = out["trees"] / out["area_ha"]
        if target_per_ha:
            out["density_vs_target_pct"] = 100 * out["stems_per_ha"] / target_per_ha
    if cover_by_zone:
        out["cover_pct"] = out["zone"].map(cover_by_zone)
    return out
