"""Find flights in a public Google Drive folder (shared "anyone with the link").

No credentials needed. Each orthomosaic (.tif) becomes one flight, named
YYYY-MM from its folder or file name, e.g. "August_2022/x.tif" -> "2022-08".
"""

from __future__ import annotations

import json
import re
from pathlib import Path

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
MONTHS.update({"sept": 9})
FULL_NAMES = ["january", "february", "march", "april", "may", "june", "july", "august",
              "september", "october", "november", "december"]


def flight_name(path: str) -> str | None:
    """YYYY-MM from a path like 'August_2022/August 2022 Orthomosaic.tif'.

    Accepts month names (full or 3-letter) next to a 4-digit year, or numeric
    dates like 2026-02, 2026_02, 202602. Returns None if no date is found.
    """
    text = path.lower()
    m = re.search(r"(20\d{2})[-_ .]?(0[1-9]|1[0-2])(?!\d)", text)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    year = re.search(r"(20\d{2})", text)
    if not year:
        return None
    for word in re.findall(r"[a-z]+", text):
        if word in FULL_NAMES:
            return f"{year.group(1)}-{FULL_NAMES.index(word) + 1:02d}"
        if word in MONTHS:
            return f"{year.group(1)}-{MONTHS[word]:02d}"
    return None


def plan_flights(files: list[tuple[str, str]], done: set[str] | None = None, dates: dict | None = None) -> list[dict]:
    """files: (path, drive_id) pairs. Returns flights to process, one per name.

    Skips non-GeoTIFF files, undated files and names already in `done`.
    If two files map to the same month, the shortest path is used (so
    'May 2022.tif' wins over 'May 2022 copy.tif').
    `dates` maps a file name (without folders) to its flight month 'YYYY-MM', for files whose
    names carry no date; it overrides the date read from the name.
    """
    dates = {str(k).lower(): str(v)[:7] for k, v in (dates or {}).items()}
    done = done or set()
    out, seen = [], set()
    for path, fid in sorted(files, key=lambda f: (len(f[0]), f[0])):
        if not path.lower().endswith((".tif", ".tiff")):
            continue
        name = dates.get(path.replace("\\", "/").split("/")[-1].lower()) or flight_name(path)
        if name is None or name in seen or name in done:
            continue
        seen.add(name)
        out.append({"name": name, "id": fid, "path": path})
    return out


def list_drive_tifs(folder_id: str) -> list[tuple[str, str]]:
    import gdown

    files = gdown.download_folder(id=folder_id, skip_download=True, quiet=True)
    return [(f.path, f.id) for f in files]


def main(argv=None):
    """Print a GitHub Actions matrix of new flights: python -m plantmore.drive FOLDER RESULTS_DIR"""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("folder_id")
    ap.add_argument("results_dir")
    ap.add_argument("--all", action="store_true", help="reprocess flights that already have results")
    a = ap.parse_args(argv)
    done = set() if a.all else {p.parent.name for p in Path(a.results_dir).glob("*/summary.json")}
    flights = plan_flights(list_drive_tifs(a.folder_id), done)
    print(json.dumps({"include": flights}))


if __name__ == "__main__":
    main()
