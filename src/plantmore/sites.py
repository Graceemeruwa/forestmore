"""Sites: one folder per plantation under sites/<site>/.

    sites/<site>/site.yaml        title, imagery link, optional flight month
    sites/<site>/boundary.geojson optional; if missing, the area covered by every flight is used

Imagery is a Google Drive link shared "anyone with the link":
  - a folder with one orthomosaic per flight (month and year in the folder or file name), or
  - a single GeoTIFF file, with its flight month given in site.yaml.

`python -m plantmore.sites plan` prints the GitHub Actions matrix of flights to process.
"""

from __future__ import annotations

import base64
import io
import json
import re
import zipfile
from datetime import date
from pathlib import Path

import yaml

from .drive import flight_name, list_drive_tifs, plan_flights

ID_RE = r"[A-Za-z0-9_-]{20,}"


def parse_drive_link(link: str) -> tuple[str, str]:
    """('folder' | 'file', id) from a Google Drive link or a bare id. Raises ValueError otherwise."""
    s = (link or "").strip()
    for kind, pat in (("folder", rf"/folders/({ID_RE})"), ("file", rf"/file/d/({ID_RE})"),
                      ("file", rf"[?&]id=({ID_RE})")):
        m = re.search(pat, s)
        if m:
            return kind, m.group(1)
    if re.fullmatch(ID_RE, s):
        return "folder", s
    raise ValueError("not a Google Drive folder or file link")


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (name or "").lower()).strip("-")
    if not s:
        raise ValueError("site name must contain letters or numbers")
    return s[:40].rstrip("-")


SOURCES = ("drone", "satellite", "both")


def site_files(title: str, imagery_link: str | None = None, boundary_geojson: str | None = None,
               flight_month: str | None = None, source: str = "drone",
               satellite_from: int = 2019) -> tuple[str, dict[str, bytes]]:
    """Files that define a new site: (slug, {repo path: content}).

    source: "drone" (drone images only), "satellite" (Sentinel-2 only, from a boundary: no drone images
    needed) or "both". Satellite sites get a dry-season NDVI map for every year from `satellite_from` on,
    added automatically each year."""
    if source not in SOURCES:
        raise ValueError(f"source must be one of {', '.join(SOURCES)}")
    slug = slugify(title)
    cfg = {"title": title.strip(), "sources": source}
    if source in ("drone", "both"):
        kind, fid = parse_drive_link(imagery_link)
        if kind == "file" and (not flight_month or not re.fullmatch(r"20\d{2}-(0[1-9]|1[0-2])", flight_month)):
            raise ValueError("a single image needs its flight month as YYYY-MM")
        cfg["imagery"] = {"type": kind, "id": fid, "link": imagery_link.strip()}
        if kind == "file":
            cfg["imagery"]["flight"] = flight_month
    if source in ("satellite", "both"):
        if source == "satellite" and not boundary_geojson:   # with drone images, the flights' footprint will do
            raise ValueError("satellite monitoring needs the site boundary")
        if not 2017 <= int(satellite_from) <= date.today().year:
            raise ValueError("the first satellite year must be 2017 or later (Sentinel-2)")
        cfg["satellite"] = {"every_dry_season": True, "from": int(satellite_from)}
    cfg["created"] = date.today().isoformat()
    files = {f"sites/{slug}/site.yaml": yaml.safe_dump(cfg, sort_keys=False).encode()}
    if boundary_geojson:
        files[f"sites/{slug}/boundary.geojson"] = boundary_geojson.encode()
    return slug, files


def prepare_satellite_sites(sites_root="sites", results_root="results", log=print) -> list[str]:
    """Write results/<site>/site_boundary.geojson for sites monitored by satellite only, so the satellite
    workflow picks them up (drone sites get theirs when their first flight is processed)."""
    out = []
    for slug, cfg in load_sites(sites_root).items():
        if cfg.get("imagery") or not cfg.get("boundary_path"):
            continue
        rdir = Path(results_root) / slug
        rdir.mkdir(parents=True, exist_ok=True)
        dest = rdir / "site_boundary.geojson"
        src = Path(cfg["boundary_path"])
        if not dest.exists() or dest.stat().st_mtime < src.stat().st_mtime:
            from .aoi import load_boundary

            load_boundary(src).to_crs(4326).to_file(dest, driver="GeoJSON")
            (rdir / "site.json").write_text(json.dumps({"title": cfg.get("title", slug), "sources": "satellite"},
                                                       indent=2))
            log(f"{slug}: satellite-only site ready")
            out.append(slug)
    return out


def package_zip(files: dict[str, bytes]) -> bytes:
    """Zip whose top folder is `sites/`, ready to drag into the repository on GitHub."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for path, data in files.items():
            z.writestr(path, data)
    return buf.getvalue()


def load_sites(root: str | Path = "sites") -> dict[str, dict]:
    out = {}
    for p in sorted(Path(root).glob("*/site.yaml")):
        cfg = yaml.safe_load(p.read_text()) or {}
        cfg["slug"] = p.parent.name
        cfg["boundary_path"] = str(p.parent / "boundary.geojson") if (p.parent / "boundary.geojson").exists() else None
        out[p.parent.name] = cfg
    return out


def plan_site(cfg: dict, done: set[str], lister=list_drive_tifs) -> list[dict]:
    im = cfg.get("imagery") or {}
    if not im:                      # satellite-only site: no drone flights to process
        return []
    if im.get("type") == "file":
        name = im.get("flight")
        if not name or name in done:
            return []
        return [{"name": name, "id": im["id"], "path": f"{name}.tif"}]
    return plan_flights(lister(im["id"]), done, im.get("dates"))


def plan_all(sites_root="sites", results_root="results", reprocess=False, lister=list_drive_tifs,
             log=lambda *a: None) -> list[dict]:
    rows = []
    for slug, cfg in load_sites(sites_root).items():
        rdir = Path(results_root) / slug
        done = set() if reprocess else {p.parent.name for p in rdir.glob("*/summary.json")}
        def listed(folder, _l=lister, _s=slug):
            files = _l(folder)
            dated = {str(k).lower(): str(v)[:7] for k, v in ((cfg.get("imagery") or {}).get("dates") or {}).items()}
            names = {f[0]: (dated.get(f[0].split("/")[-1].lower()) or flight_name(f[0])
                            if f[0].lower().endswith((".tif", ".tiff")) else "not a GeoTIFF") for f in files}
            log(f"{_s}: {len(files)} file(s) in the folder: " +
                "; ".join(f"{p} -> {n or 'no date in name'}" for p, n in names.items()))
            log(f"{_s}: already processed: {', '.join(sorted(done)) or 'none'}")
            return files

        try:
            for f in plan_site(cfg, done, listed):
                rows.append({"site": slug, **f})
        except Exception as e:  # one unreachable folder should not stop the others
            log(f"{slug}: could not list imagery ({type(e).__name__}: {e})")
    return rows


def commit_files(files: dict[str, bytes], repo: str, token: str, message: str, branch: str = "main",
                 opener=None) -> list[str]:
    """Create or update files in a GitHub repository through the contents API. Returns the paths written."""
    import urllib.error
    import urllib.request

    opener = opener or urllib.request.urlopen
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "plantmore"}
    written = []
    for path, data in files.items():
        url = f"https://api.github.com/repos/{repo}/contents/{path}"
        sha = None
        try:
            with opener(urllib.request.Request(f"{url}?ref={branch}", headers=headers)) as r:
                sha = json.loads(r.read()).get("sha")
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
        body = {"message": message, "content": base64.b64encode(data).decode(), "branch": branch}
        if sha:
            body["sha"] = sha
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="PUT")
        with opener(req) as r:
            r.read()
        written.append(path)
    return written


def github_list(repo: str, token: str, path: str, branch: str = "main", opener=None) -> list[str]:
    """Names in a folder of a GitHub repository ([] if it does not exist yet)."""
    import urllib.error
    import urllib.request

    opener = opener or urllib.request.urlopen
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/contents/{path}?ref={branch}",
                                 headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                                          "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "geoforest"})
    try:
        with opener(req, timeout=15) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return []
        raise
    return [d["name"] for d in data] if isinstance(data, list) else []


def delete_site(slug: str, repo: str, token: str, branch: str = "main", opener=None) -> int:
    """Remove sites/<slug>/ and results/<slug>/ from the repository in one commit (Git data API).
    Returns the number of files removed."""
    import urllib.request

    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", slug or ""):
        raise ValueError("not a site name")
    opener = opener or urllib.request.urlopen
    base = f"https://api.github.com/repos/{repo}"
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "geoforest"}

    def call(url, data=None, method="GET"):
        req = urllib.request.Request(url, data=None if data is None else json.dumps(data).encode(),
                                     headers=headers, method=method)
        with opener(req) as r:
            return json.loads(r.read())

    head = call(f"{base}/git/ref/heads/{branch}")["object"]["sha"]
    tree_sha = call(f"{base}/git/commits/{head}")["tree"]["sha"]
    tree = call(f"{base}/git/trees/{tree_sha}?recursive=1")
    if tree.get("truncated"):
        raise RuntimeError("repository tree too large to edit in one step")
    prefixes = (f"sites/{slug}/", f"results/{slug}/")
    blobs = [e for e in tree["tree"] if e["type"] == "blob"]
    keep = [{"path": e["path"], "mode": e["mode"], "type": "blob", "sha": e["sha"]}
            for e in blobs if not e["path"].startswith(prefixes)]
    removed = len(blobs) - len(keep)
    if removed == 0:
        return 0
    new_tree = call(f"{base}/git/trees", {"tree": keep}, "POST")["sha"]
    commit = call(f"{base}/git/commits", {"message": f"Remove site {slug}", "tree": new_tree, "parents": [head]},
                  "POST")["sha"]
    call(f"{base}/git/refs/heads/{branch}", {"sha": commit}, "PATCH")
    return removed


def merge_results(incoming: str | Path, results_root: str | Path = "results", sites_root: str | Path = "sites",
                  log=print) -> list[str]:
    """Move processed flights from incoming/<site>/<flight>/ into results/, then for each touched site
    write site_boundary.geojson (the site's own boundary if given, else the area every flight covers),
    flights.json and site.json. Returns the touched sites."""
    import shutil

    incoming, results_root = Path(incoming), Path(results_root)
    touched = []
    for site_dir in sorted(p for p in incoming.glob("*") if p.is_dir()):
        for fdir in sorted(p for p in site_dir.glob("*") if (p / "summary.json").exists()):
            dest = results_root / site_dir.name / fdir.name
            if dest.exists():
                shutil.rmtree(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(fdir, dest)
            log(f"{site_dir.name}/{fdir.name}: saved")
        touched.append(site_dir.name)
    cfgs = load_sites(sites_root)
    for slug in touched:
        rdir = results_root / slug
        cfg = cfgs.get(slug, {})
        write_site_outputs(rdir, cfg)
    return touched


def write_site_outputs(rdir: Path, cfg: dict):
    from .aoi import load_boundary
    from .process import common_boundary

    rdir = Path(rdir)
    fps = sorted(rdir.glob("*/footprint.geojson"))
    if cfg.get("boundary_path"):
        b = load_boundary(cfg["boundary_path"])
        b.to_crs(4326).to_file(rdir / "site_boundary.geojson", driver="GeoJSON")
    elif fps:
        common_boundary(fps, rdir / "site_boundary.geojson")
    rows = [json.loads(p.read_text()) for p in sorted(rdir.glob("*/summary.json"))]
    (rdir / "flights.json").write_text(json.dumps(rows, indent=2))
    (rdir / "site.json").write_text(json.dumps({"title": cfg.get("title", rdir.name),
                                                "imagery": cfg.get("imagery", {})}, indent=2))


def main(argv=None):
    import argparse
    import sys

    ap = argparse.ArgumentParser(prog="python -m plantmore.sites")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="print the matrix of flights to process for every site")
    p.add_argument("--sites", default="sites")
    p.add_argument("--results", default="results")
    p.add_argument("--all", action="store_true")
    m = sub.add_parser("merge", help="move processed flights into results/ and rebuild site files")
    m.add_argument("--incoming", required=True)
    m.add_argument("--sites", default="sites")
    m.add_argument("--results", default="results")
    sp = sub.add_parser("satellite-sites", help="prepare satellite-only sites for the satellite workflow")
    sp.add_argument("--sites", default="sites")
    sp.add_argument("--results", default="results")
    a = ap.parse_args(argv)
    if a.cmd == "satellite-sites":
        print(json.dumps({"sites": prepare_satellite_sites(a.sites, a.results)}))
        return
    if a.cmd == "plan":
        rows = plan_all(a.sites, a.results, a.all, log=lambda msg: print(msg, file=sys.stderr))
        print(json.dumps({"include": rows}))
    else:
        print(json.dumps({"sites": merge_results(a.incoming, a.results, a.sites)}))


if __name__ == "__main__":
    main()


__all__ = ["parse_drive_link", "slugify", "site_files", "package_zip", "load_sites", "plan_site", "plan_all",
           "commit_files", "flight_name", "prepare_satellite_sites", "SOURCES"]
