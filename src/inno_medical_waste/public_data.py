"""Download and load public healthcare-waste datasets for maturity level 5.

Primary: Eurostat env_wasgen W05 (Health care and biological wastes).
External: NHS England ERIC 2022/23 site-level clinical waste volumes (OGL).
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

EUROSTAT_URLS = {
    "tonnes": (
        "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/"
        "env_wasgen/A.T.HAZ_NHAZ.TOTAL_HH.W05.?format=SDMX-CSV&compressed=false",
        "eurostat_env_wasgen_W05_TOTAL_HH_T.csv",
    ),
    "kg_hab": (
        "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/"
        "env_wasgen/A.KG_HAB.HAZ_NHAZ.TOTAL_HH.W05.?format=SDMX-CSV&compressed=false",
        "eurostat_env_wasgen_W05_TOTAL_HH_KG_HAB.csv",
    ),
    "haz_tonnes": (
        "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/"
        "env_wasgen/A.T.HAZ.TOTAL_HH.W05.?format=SDMX-CSV&compressed=false",
        "eurostat_env_wasgen_W05_TOTAL_HH_HAZ_T.csv",
    ),
    "ep_hh_tonnes": (
        "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/"
        "env_wasgen/A.T.HAZ_NHAZ.EP_HH.W05.?format=SDMX-CSV&compressed=false",
        "eurostat_env_wasgen_W05_EP_HH_T.csv",
    ),
}

ERIC_URL = "https://files.digital.nhs.uk/F0/5A4990/ERIC%20-%202022_23%20-%20Report.xlsx"
ERIC_NAME = "eric_2022_23_report.xlsx"

AGG_GEOS = {
    "EU27_2020",
    "EU28",
    "EA19",
    "EA20",
    "EFTA",
    "EU15",
    "EU25",
    "EU27_2007",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path, force: bool = False) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        return {
            "url": url,
            "path": str(dest.relative_to(ROOT)),
            "bytes": dest.stat().st_size,
            "sha256": _sha256(dest),
            "downloaded": False,
        }
    req = urllib.request.Request(url, headers={"User-Agent": "inno-medical-waste/0.5 research"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        out.write(resp.read())
    return {
        "url": url,
        "path": str(dest.relative_to(ROOT)),
        "bytes": dest.stat().st_size,
        "sha256": _sha256(dest),
        "downloaded": True,
        "utc": datetime.now(timezone.utc).isoformat(),
    }


def download_all(force: bool = False) -> dict:
    """Fetch Eurostat W05 extracts and NHS ERIC report; write manifest + checksums."""
    RAW.mkdir(parents=True, exist_ok=True)
    files = {}
    for key, (url, name) in EUROSTAT_URLS.items():
        files[key] = _download(url, RAW / name, force=force)
    files["eric"] = _download(ERIC_URL, RAW / ERIC_NAME, force=force)
    manifest = {
        "package": "inno_medical_waste",
        "maturity_claim": 5,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "licence": {
            "eurostat": "Eurostat data reuse policy (free reuse with attribution; https://ec.europa.eu/eurostat/about-us/policies/copyright)",
            "eric": "UK Open Government Licence v3.0 (https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)",
        },
        "sources": {
            "eurostat_table": "env_wasgen — Generation of waste by waste category, hazardousness and NACE Rev. 2 activity; waste=W05 Health care and biological wastes",
            "eric": "NHS England Estates Returns Information Collection (ERIC) 2022/23 Site Level Data",
        },
        "files": files,
    }
    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with open(RAW / "checksums.sha256", "w", encoding="utf-8") as f:
        for meta in files.values():
            f.write(f"{meta['sha256']}  {Path(meta['path']).name}\n")
    return manifest


def _read_eurostat(path: Path, value_name: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={"TIME_PERIOD": "year", "OBS_VALUE": value_name, "OBS_FLAG": "flag"})
    df["year"] = df["year"].astype(int)
    df[value_name] = pd.to_numeric(df[value_name], errors="coerce")
    return df[["geo", "year", value_name, "flag"]]


def load_eurostat_panel(exclude_aggregates: bool = True) -> pd.DataFrame:
    tonnes = _read_eurostat(RAW / EUROSTAT_URLS["tonnes"][1], "tonnes")
    kg = _read_eurostat(RAW / EUROSTAT_URLS["kg_hab"][1], "kg_hab")
    haz = _read_eurostat(RAW / EUROSTAT_URLS["haz_tonnes"][1], "haz_tonnes")
    panel = tonnes.merge(kg[["geo", "year", "kg_hab"]], on=["geo", "year"], how="outer")
    panel = panel.merge(haz[["geo", "year", "haz_tonnes"]], on=["geo", "year"], how="outer")
    if exclude_aggregates:
        panel = panel[~panel["geo"].isin(AGG_GEOS)].copy()
    panel["haz_share"] = panel["haz_tonnes"] / panel["tonnes"].replace(0, np.nan)
    panel = panel.sort_values(["geo", "year"]).reset_index(drop=True)
    panel["log_tonnes"] = np.log1p(panel["tonnes"].clip(lower=0))
    panel["yoy_log"] = panel.groupby("geo")["log_tonnes"].diff()
    panel["missing_tonnes"] = panel["tonnes"].isna().astype(int)
    return panel


def load_eric_sites() -> pd.DataFrame:
    """Extract site-level clinical waste intensity features from ERIC 2022/23."""
    from openpyxl import load_workbook

    path = RAW / ERIC_NAME
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb["Site Level Data"]
    rows = list(ws.iter_rows(values_only=True))
    header = [str(c).strip() if c is not None else f"col_{i}" for i, c in enumerate(rows[12])]
    data = rows[13:]
    df = pd.DataFrame(data, columns=header)

    def col(substr: str) -> str:
        for c in df.columns:
            if substr.lower() in str(c).lower():
                return c
        raise KeyError(substr)

    keep = {
        "trust_code": col("Trust Code"),
        "trust_name": col("Trust Name"),
        "region": col("Commissioning Region"),
        "trust_type": col("Trust Type"),
        "site_code": col("Site Code"),
        "site_name": col("Site Name"),
        "site_type": col("Site Type"),
        "occupied_m2": col("Occupied floor area"),
        "incin_t": "Incineration (clinical waste) volume (Tonnes)",
        "alt_t": "Alternative Treatment (clinical waste) volume (Tonnes)",
        "offensive_t": "Offensive waste volume (Tonnes)",
        "onsite_t": "Clinical waste (excluding incineration) processed on site volume (Tonnes)",
        "municipal_t": "Clinical waste processed at municipal waste plants volumeu (Tonnes)",
        "incin_cost": "Incineration (clinical waste) cost (£)",
        "alt_cost": "Alternative Treatment (clinical waste) cost (£)",
    }
    out = pd.DataFrame({k: df[v] for k, v in keep.items() if v in df.columns})
    for c in [
        "occupied_m2",
        "incin_t",
        "alt_t",
        "offensive_t",
        "onsite_t",
        "municipal_t",
        "incin_cost",
        "alt_cost",
    ]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    vol_cols = [c for c in ["incin_t", "alt_t", "offensive_t", "onsite_t", "municipal_t"] if c in out.columns]
    out["clinical_t"] = out[vol_cols].fillna(0).sum(axis=1)
    out["clinical_cost"] = out[["incin_cost", "alt_cost"]].fillna(0).sum(axis=1) if "incin_cost" in out else np.nan
    out = out[(out["occupied_m2"].fillna(0) > 500) & (out["clinical_t"] >= 0)].copy()
    out["intensity_t_per_1000m2"] = 1000.0 * out["clinical_t"] / out["occupied_m2"]
    out["cost_per_t"] = out["clinical_cost"] / out["clinical_t"].replace(0, np.nan)
    out["zero_clinical"] = (out["clinical_t"] <= 0).astype(int)
    out["year"] = 2022
    return out.reset_index(drop=True)


def write_processed() -> dict:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    panel = load_eurostat_panel()
    eric = load_eric_sites()
    panel_path = PROCESSED / "eurostat_w05_panel.csv"
    eric_path = PROCESSED / "eric_2022_23_sites.csv"
    panel.to_csv(panel_path, index=False)
    eric.to_csv(eric_path, index=False)
    return {
        "eurostat_rows": int(len(panel)),
        "eurostat_geos": int(panel["geo"].nunique()),
        "eurostat_years": sorted(map(int, panel["year"].dropna().unique().tolist())),
        "eric_sites": int(len(eric)),
        "paths": {"panel": str(panel_path.relative_to(ROOT)), "eric": str(eric_path.relative_to(ROOT))},
    }
