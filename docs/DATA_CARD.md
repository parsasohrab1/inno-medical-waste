# Data card — inno-medical-waste

## Public datasets (maturity level 5)

### Eurostat `env_wasgen` — W05 Health care and biological wastes
- **URL (tonnes):** `https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/env_wasgen/A.T.HAZ_NHAZ.TOTAL_HH.W05.?format=SDMX-CSV&compressed=false`
- **Also fetched:** kg per capita; hazardous tonnes; EP_HH tonnes slice.
- **Local paths:** `data/raw/eurostat_env_wasgen_W05_*.csv`
- **Checksums:** `data/raw/checksums.sha256` · manifest: `data/raw/manifest.json`
- **Licence:** Eurostat data reuse policy (free reuse with attribution).
- **Use:** country–year panel for held-out anomaly / compliance scoring.

### NHS England ERIC 2022/23 Site Level Data
- **URL:** `https://files.digital.nhs.uk/F0/5A4990/ERIC%20-%202022_23%20-%20Report.xlsx`
- **Local path:** `data/raw/eric_2022_23_report.xlsx`
- **Licence:** UK Open Government Licence v3.0.
- **Use:** external site-level clinical waste intensity / cost anomaly evaluation (leave-one-region-out).

## Lab synthetic custody tables
- **Source:** `python -m inno_medical_waste generate` (deterministic).
- **Path:** `data/sample/*.csv`
- **Use:** unit tests for QR / stage rules only — **not** presented as real hospital data.

## Privacy
No patient-identifiable data. ERIC site names/codes are public estates statistics.
