# inno-medical-waste

**Hospital Waste Tracking & Compliance**

Maturity level **5** — validated prototype on **real public** healthcare-waste statistics (Eurostat + NHS ERIC), with a reproducible one-command pipeline, tests, held-out/external evaluation, figures, and `results/results.json`.

Lab chain-of-custody / QR components remain available; they are **not** claimed as hospital field deployment.

## Maturity level 5 evidence

| Item | Detail |
|---|---|
| **Primary public data** | Eurostat `env_wasgen`, waste category **W05** (Health care and biological wastes), NACE `TOTAL_HH`, units tonnes / kg per capita / hazardous tonnes. API SDMX-CSV. |
| **External public data** | NHS England **ERIC 2022/23** Site Level Data — clinical waste volumes & costs, occupied floor area (UK Open Government Licence v3.0). |
| **Download date (UTC)** | Recorded in `data/raw/manifest.json` (also SHA-256 in `data/raw/checksums.sha256`). |
| **Licence** | Eurostat reuse policy (attribution); ERIC under [OGL v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). |
| **Reproduce (one command)** | `pip install -r requirements.txt && PYTHONPATH=src python -m inno_medical_waste maturity5` |
| **Outputs** | `results/results.json`, `figures/fig1`–`fig5`, `data/processed/*.csv` |
| **Held-out protocol** | Eurostat: train ≤2016, conformal calib 2014–2016, test ≥2018 with **injected** anomalies on real baselines. |
| **External protocol** | ERIC: train on all commissioning regions except one held-out region; inject site-level intensity/cost anomalies. |
| **Baselines** | YoY z-score, peer IQR, Isolation Forest, conformal MAD residual scoring. |
| **Headline metrics** | See `results/results.json` → `headline` (Isolation Forest best ROC-AUC on both Eurostat hold-out and ERIC external in the reference run). |

### Honest limits (do not over-claim)

- Software methods study on **public aggregate / estates statistics** — **not** a hospital deployment, **not** closed-loop control, **not** clinical decision support, **not** regulatory certification.
- Injected anomalies measure detector sensitivity on real series; they are **not** field-observed custody violations.
- ERIC is a **single** reporting year; multi-year site temporal generalization is not claimed.
- QR / stage-tracking rules use illustrative time/weight thresholds; official ministry limits must be configured before any operational use.

## Product scope

- Register and track waste bags (QR with mod-97 check digits; five custody stages; six compliance rules) — lab path.
- **Public-data compliance analytics:** country-year and site-level waste-stream anomaly / compliance scoring with false-alarm-aware thresholds.

## Quick start

```bash
pip install -r requirements.txt
export PYTHONPATH=src

# Maturity level 5 public-data evaluation (downloads if needed; writes results + figures)
python -m inno_medical_waste maturity5

# Optional lab components (synthetic custody records)
python -m inno_medical_waste generate --out data/sample
python -m inno_medical_waste validate
python -m inno_medical_waste demo
python -m unittest discover -s tests -v
```

## Reference headline numbers (from committed `results/results.json`)

Re-run to refresh; manuscript numbers must match the JSON from the same run.

- Eurostat hold-out (37 countries, test ≥2018, 21 injected): Isolation Forest **ROC-AUC ≈ 0.87**, recall ≈ 0.71, precision ≈ 0.60.
- ERIC external region hold-out (≈373 test sites): Isolation Forest **ROC-AUC ≈ 0.81**.

Bootstrap 95% intervals are stored under each method in `results/results.json`.

## Data card

See [docs/DATA_CARD.md](docs/DATA_CARD.md). Raw files live under `data/raw/` with checksums.

## Notes

Author of the associated journal pack: **Mohammad Parsa Sohrabi** (محمد پارسا سهرابی). Independent researcher. Outputs support environmental / estates analytics research only.
