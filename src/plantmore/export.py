"""Downloads: a data package (zip of GeoTIFFs, CSVs and GeoJSON) and a PDF field bulletin.

Everything here works on arrays already on the site grid, so the app can build
both files in memory in a second or two.
"""

from __future__ import annotations

import io
import json
import zipfile
from datetime import date

import numpy as np


# ---------------------------------------------------------------- GeoTIFF bytes

def geotiff_bytes(arr: np.ndarray, transform, crs: str, nodata=None, descriptions=None) -> bytes:
    """A compressed GeoTIFF of a (h, w) or (bands, h, w) array, in memory."""
    from rasterio.io import MemoryFile

    a = arr if arr.ndim == 3 else arr[None]
    prof = dict(driver="GTiff", width=a.shape[2], height=a.shape[1], count=a.shape[0], dtype=str(a.dtype),
                crs=crs, transform=transform, compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    if nodata is not None:
        prof["nodata"] = nodata
    with MemoryFile() as mem:
        with mem.open(**prof) as dst:
            dst.write(a)
            for i, d in enumerate(descriptions or [], start=1):
                dst.set_band_description(i, d)
        return mem.read()


def cover_layer(cover_pct: np.ndarray) -> np.ndarray:
    """Green cover % per cell as uint8 0-100, 255 = no data."""
    out = np.full(cover_pct.shape, 255, "uint8")
    ok = np.isfinite(cover_pct)
    out[ok] = np.clip(np.round(cover_pct[ok]), 0, 100).astype("uint8")
    return out


README = """GeoForest data package
=====================
Site: {site}
Flights: {fa} (main), compared with {fb}
Created: {today}
Coordinate system: {crs} (UTM zone 31N, metres). Grid cell: {res} m.

Files
- vegetation_change_<from>_to_<to>.tif : drone vegetation change, 0.5 m. 1 became vegetated, 2 lost vegetation,
  3 vegetated in both years, 0 not vegetated in either year, 6 water (4 denser and 5 thinner appear only for flights without a Random Forest map), 255 outside the site
- ndvi_<YYYY-MM>.tif : Sentinel-2, 10 m, one per dry season. Band 1 NDVI, band 2 number of clear looks,
  band 3 share of looks that are water, band 4 median MNDWI (water where above -0.2)
- ndvi_change_<from>_to_<to>.tif : NDVI difference (later minus earlier), 10 m
- plantable.tif : 1 = plantable open ground (drone flight {dry})
- plants_{dry}.csv / plants_{dry}.geojson : trees and young plants, latitude, longitude, crown size and the flight in
  which each was mapped (once the canopy has closed, plants mapped earlier whose spot is still green are kept)
- tree_crowns_height_model.csv : tree tops from the drone height model, latitude, longitude, height (m), if available
- canopy_height_05m.tif : canopy height above the estimated ground (m), drone height model, if available
- zones.csv : per-zone summary; boundary.geojson : site boundary
Counts, heights and areas are estimates until checked against field plots.
"""


def data_package(files: dict[str, bytes | str], readme: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.txt", readme)
        for name, data in files.items():
            z.writestr(name, data if isinstance(data, (bytes, str)) else bytes(data))
    return buf.getvalue()


def plants_geojson(df) -> str:
    feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [float(r["Longitude"]), float(r["Latitude"])]},
              "properties": {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in r.items()
                             if k not in ("Latitude", "Longitude")}}
             for r in df.to_dict("records")]
    return json.dumps({"type": "FeatureCollection", "features": feats})


# ---------------------------------------------------------------- PDF bulletin

GREEN = "#1f6b45"


def _map_extent(grid):
    left, bottom, right, top = grid.bounds
    return [left, right, bottom, top]


from .mapframe import frame_axes  # noqa: E402


def _scalebar(ax, grid, length_m=100):
    left, bottom, right, top = grid.bounds
    x0, y0 = left + (right - left) * 0.05, bottom + (top - bottom) * 0.05
    ax.plot([x0, x0 + length_m], [y0, y0], color="black", lw=3, solid_capstyle="butt")
    ax.plot([x0, x0 + length_m], [y0, y0], color="white", lw=1.2, solid_capstyle="butt")
    ax.text(x0 + length_m / 2, y0 + (top - bottom) * 0.02, f"{length_m} m", ha="center", fontsize=7)
    ax.annotate("N", xy=(right - (right - left) * 0.06, top - (top - bottom) * 0.06),
                xytext=(right - (right - left) * 0.06, top - (top - bottom) * 0.16),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1), ha="center", fontsize=8, fontweight="bold")


MAX_ZONE_ROWS = 16


def _fmt(v) -> str:
    """Whole numbers (ints) without decimals, other numbers with two."""
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "-"
        return f"{v:,.2f}"
    return str(v)


def _rgb_image(rgb):
    img = np.nan_to_num(rgb, nan=255).transpose(1, 2, 0)
    return np.clip(img, 0, 255).astype("uint8")


def bulletin_pdf(info: dict, rgb: np.ndarray, grid, plants_xy_big, plants_xy_young, change: np.ndarray,
                 plantable: np.ndarray, zones_table, ndvi: dict | None = None, before: dict | None = None) -> bytes:
    """Two-page A4 PDF. Page 1: the compared flight (`before`: rgb, big, young) and the main flight side by side,
    then the change map. Page 2: satellite NDVI maps, zones and notes.

    info: site, flight_a, flight_b, dry_flight, kpis (list of (label, value)), notes (list of str), refs (list of str)
    rgb: (3, h, w) float on the site grid; change: uint8 codes; plantable: bool; ndvi: {"a": arr, "b": arr} or None.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    ext = _map_extent(grid)
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        # ---- page 1
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.06, 0.955, "GeoForest field bulletin", fontsize=18, fontweight="bold", color=GREEN)
        fig.text(0.06, 0.93, f"{info['site']}", fontsize=10.5)
        fig.text(0.06, 0.912, f"Main flight: {info['flight_a']}   Compared with: {info['flight_b']}   "
                              f"Created: {date.today().isoformat()}", fontsize=8.5, color="#555")
        kpis = info["kpis"]
        n = len(kpis)
        for i, (lab, val) in enumerate(kpis):
            x = 0.06 + i * (0.88 / n)
            fig.patches.append(matplotlib.patches.FancyBboxPatch((x, 0.835), 0.88 / n - 0.012, 0.06,
                               boxstyle="round,pad=0.004,rounding_size=0.01", transform=fig.transFigure,
                               facecolor="#eef5f0", edgecolor="#cfe0d5"))
            fig.text(x + 0.012, 0.875, lab, fontsize=7.5, color="#456")
            fig.text(x + 0.012, 0.847, val, fontsize=14, fontweight="bold")

        def drone_panel(ax, img, big, young, title, plantable_mask=None):
            ax.imshow(_rgb_image(img), extent=ext, interpolation="bilinear")
            if plantable_mask is not None:
                pa = np.ma.masked_where(~plantable_mask, plantable_mask.astype(float))
                ax.imshow(pa, extent=ext, cmap=ListedColormap(["#ffc400"]), alpha=0.45, interpolation="nearest")
            if big is not None and len(big):
                ax.scatter(big[:, 0], big[:, 1], s=2.5, c="#006400", edgecolors="white", linewidths=0.15)
            if young is not None and len(young):
                ax.scatter(young[:, 0], young[:, 1], s=0.8, c="#c4f01e", linewidths=0)
            ax.set_title(title, fontsize=8.5, loc="left")
            frame_axes(ax, grid, coordinates=False)

        if before is not None:
            axb = fig.add_axes([0.06, 0.50, 0.42, 0.30])
            drone_panel(axb, before["rgb"], before.get("big"), before.get("young"), f"Drone image {info['flight_b']}")
            ax1 = fig.add_axes([0.52, 0.50, 0.42, 0.30])
            drone_panel(ax1, rgb, plants_xy_big, plants_xy_young, f"Drone image {info['flight_a']}", plantable)
        else:
            ax1 = fig.add_axes([0.06, 0.50, 0.88, 0.30])
            drone_panel(ax1, rgb, plants_xy_big, plants_xy_young, f"Drone image {info['flight_a']}", plantable)
        fig.text(0.06, 0.455, info.get("plants_note") or ("Trees (dark green) and young plants (lemon green) detected in each flight; "
                                                          f"plantable ground (orange) in {info['flight_a']}."),
                 fontsize=7.5, color="#333")

        ax2 = fig.add_axes([0.06, 0.07, 0.62, 0.35])
        classes = info.get("change_classes") or [(1, "Became green", "#28aa3c"), (2, "Lost green cover", "#dc3228")]
        img = np.ones(change.shape + (4,), "float32")
        img[..., 3] = 0
        from matplotlib.colors import to_rgba

        present = []
        for code, name, colour in classes:
            sel = change == code
            if sel.any():
                img[sel] = to_rgba(colour)
                present.append(Patch(color=colour, label=name))
        ax2.imshow(img, extent=ext, interpolation="nearest")
        ax2.legend(handles=present, loc="upper left", bbox_to_anchor=(1.03, 1.0), fontsize=7.5, frameon=False)
        ax2.set_title(info.get("change_title", f"Change in green cover, {info['flight_b']} to {info['flight_a']}"),
                      fontsize=8.5, loc="left")
        frame_axes(ax2, grid, coordinates=False)
        pdf.savefig(fig)
        plt.close(fig)

        # ---- page 2
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.06, 0.955, "Zones, satellite NDVI and notes", fontsize=14, fontweight="bold", color=GREEN)
        y = 0.93
        if ndvi and any(ndvi.get(k) is not None for k in ("a", "b")):
            axs = [fig.add_axes([0.06, 0.66, 0.42, 0.25]), fig.add_axes([0.52, 0.66, 0.42, 0.25])]
            for ax, key, lab in zip(axs, ("b", "a"), (info["flight_b"], info["flight_a"])):
                arr = ndvi.get(key)
                if arr is not None:
                    wat = ndvi.get(f"water_{key}")
                    inside = ndvi.get("inside")
                    if inside is not None:
                        from .render import fill_gaps

                        arr = fill_gaps(arr, inside & (~wat if wat is not None else True), max_px=20)
                    im = ax.imshow(arr, extent=ext, cmap="RdYlGn", vmin=0, vmax=0.9, interpolation="nearest")
                    if wat is not None and wat.any():
                        ax.imshow(np.ma.masked_where(~wat, wat.astype(float)), extent=ext,
                                  cmap=ListedColormap(["#3478c8"]), interpolation="nearest")
                    mean = float(np.nanmean(arr)) if np.isfinite(arr).any() else float("nan")
                    ax.set_title(f"Sentinel-2 NDVI {lab} (mean {mean:.2f})", fontsize=8.5, loc="left")
                else:
                    ax.text(0.5, 0.5, "not available", ha="center", transform=ax.transAxes)
                frame_axes(ax, grid, fontsize=5.5)
            cax = fig.add_axes([0.06, 0.595, 0.88, 0.008])
            fig.colorbar(im, cax=cax, orientation="horizontal").ax.tick_params(labelsize=7)
            fig.legend(handles=[Patch(color="#3478c8", label="Water")], loc="upper right",
                       bbox_to_anchor=(0.94, 0.625), fontsize=7, frameon=False)
            y = 0.555
        cols = list(zones_table.columns)
        rows = zones_table.head(MAX_ZONE_ROWS).values.tolist()
        tab_ax = fig.add_axes([0.06, y - 0.36, 0.88, 0.34])
        tab_ax.axis("off")
        tab_ax.set_title(f"Zones (top {MAX_ZONE_ROWS} by plantable area)", fontsize=9, loc="left")
        if rows:
            t = tab_ax.table(cellText=[[_fmt(v) for v in r] for r in rows],
                             colLabels=cols, loc="upper left", cellLoc="right", colLoc="center")
            t.auto_set_font_size(False)
            t.set_fontsize(6.5)
            t.scale(1, 1.15)
        ny = y - 0.36
        fig.text(0.06, ny, "Notes", fontsize=9, fontweight="bold")
        for i, line in enumerate(info.get("notes", [])):
            fig.text(0.06, ny - 0.018 * (i + 1), f"- {line}", fontsize=7.2, wrap=True)
        ry = ny - 0.018 * (len(info.get("notes", [])) + 2)
        fig.text(0.06, ry, "Key references", fontsize=9, fontweight="bold")
        for i, line in enumerate(info.get("refs", [])):
            fig.text(0.06, ry - 0.018 * (i + 1), line, fontsize=6.5, color="#333")
        pdf.savefig(fig)
        plt.close(fig)
    return buf.getvalue()
