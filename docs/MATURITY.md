# Maturity evidence — inno-medical-waste

**Claim: maturity level 5** (validated prototype on real public data with reproducible outputs).

| Level | Evidence |
|---|---|
| 2 | Need + success criteria defined in README. |
| 3 | Lab PoC: QR / stage / compliance rules (`src/inno_medical_waste/core.py`). |
| 4 | Lab component acceptance tests on synthetic custody records (`validate` CLI + CI). |
| **5** | Public Eurostat W05 + NHS ERIC evaluation (`maturity5` CLI): held-out years, external region, baselines, bootstrap CIs, figures, `results/results.json`. |

## Reproduce
```bash
pip install -r requirements.txt
PYTHONPATH=src python -m inno_medical_waste maturity5
```

## Limits
See README “Honest limits”. No plant/hospital deployment, clinical use, or closed-loop claims.
