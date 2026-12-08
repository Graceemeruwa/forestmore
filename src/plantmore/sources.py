"""Where flights come from: a local folder or a Google Drive folder.

Expected layout (one subfolder per flight):

    <root>/
      2022-03_awba/  flight.yaml  ortho.tif  [dsm.tif]
      2026-02_awba/  flight.yaml  ortho.tif
"""

from __future__ import annotations

import os
from pathlib import Path

from .flight import Flight


def local_flights(root: str | Path) -> list[Flight]:
    root = Path(root)
    return sorted((Flight.from_yaml(p) for p in root.glob("*/flight.yaml")), key=lambda f: f.date)


def new_flights(flights: list[Flight], results_dir: str | Path) -> list[Flight]:
    """Flights that have no results yet."""
    results_dir = Path(results_dir)
    return [f for f in flights if not (results_dir / str(f.date) / "done.json").exists()]


def gdrive_service():
    """Drive client from a service account key given at run time.

    The key path comes from PLANTMORE_GDRIVE_KEY (a CI secret or local env var).
    Never commit the key. Share the flight folder with the service account email.
    """
    from google.oauth2 import service_account
    from googleapiclient.discovery import build

    key = os.environ.get("PLANTMORE_GDRIVE_KEY")
    if not key:
        raise RuntimeError("set PLANTMORE_GDRIVE_KEY to the service account key path")
    creds = service_account.Credentials.from_service_account_file(
        key, scopes=["https://www.googleapis.com/auth/drive.readonly"]
    )
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def gdrive_sync(folder_id: str, dest: str | Path) -> Path:
    """Download flight subfolders not yet present locally.

    TODO: finish once Drive access is confirmed; large orthomosaics are streamed
    in chunks with MediaIoBaseDownload.
    """
    raise NotImplementedError("Drive sync is finished once folder access is confirmed")
