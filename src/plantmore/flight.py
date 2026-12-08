"""Flight record: what each drone flight contains and which analyses it supports.

Every flight folder carries a flight.yaml, for example:

    date: 2026-02-14
    camera: DJI Mavic 3E
    bands: [red, green, blue]      # add nir for multispectral
    orthomosaic: ortho.tif
    dsm: null                      # dsm.tif if available
    dtm: null
    raw_photos: false
    calibrated: false              # reflectance panel / sunlight sensor used
    gsd_cm: 3.0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml


@dataclass
class Flight:
    date: date
    orthomosaic: str
    bands: list[str] = field(default_factory=lambda: ["red", "green", "blue"])
    camera: str | None = None
    dsm: str | None = None
    dtm: str | None = None
    raw_photos: bool = False
    calibrated: bool = False
    gsd_cm: float | None = None
    folder: Path | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Flight":
        path = Path(path)
        data = yaml.safe_load(path.read_text())
        if "date" not in data or "orthomosaic" not in data:
            raise ValueError(f"{path}: flight.yaml needs at least 'date' and 'orthomosaic'")
        data["bands"] = [b.lower() for b in data.get("bands", ["red", "green", "blue"])]
        return cls(folder=path.parent, **data)

    @property
    def has_nir(self) -> bool:
        return "nir" in self.bands

    @property
    def has_elevation(self) -> bool:
        return self.dsm is not None

    def supported(self) -> dict[str, bool]:
        """Which analyses this flight can support."""
        return {
            "cover": True,
            "trees": True,
            "greenness_rgb": True,
            "ndvi": self.has_nir,
            "ndvi_comparable_between_dates": self.has_nir and self.calibrated,
            "height": self.has_elevation,
            "slope_exclusion": self.dtm is not None or self.dsm is not None,
        }
