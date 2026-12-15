import json
import os
import unittest
from pathlib import Path

from inno_medical_waste import anomaly, public_data


ROOT = Path(__file__).resolve().parents[1]


class TestPublicData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Prefer cached raw files; download if missing (CI with network).
        need = [
            ROOT / "data/raw/eurostat_env_wasgen_W05_TOTAL_HH_T.csv",
            ROOT / "data/raw/eurostat_env_wasgen_W05_TOTAL_HH_KG_HAB.csv",
            ROOT / "data/raw/eurostat_env_wasgen_W05_TOTAL_HH_HAZ_T.csv",
            ROOT / "data/raw/eric_2022_23_report.xlsx",
        ]
        if not all(p.exists() for p in need):
            public_data.download_all()

    def test_eurostat_panel_has_real_countries(self):
        panel = public_data.load_eurostat_panel()
        self.assertGreater(panel["geo"].nunique(), 15)
        self.assertGreater(panel["year"].nunique(), 5)
        self.assertTrue({"DE", "FR", "IT"} <= set(panel["geo"]))
        self.assertFalse(panel["tonnes"].isna().all())

    def test_eric_sites_have_clinical_intensity(self):
        sites = public_data.load_eric_sites()
        self.assertGreater(len(sites), 100)
        self.assertTrue((sites["occupied_m2"] > 0).all())
        self.assertIn("intensity_t_per_1000m2", sites.columns)

    def test_injection_and_metrics_shapes(self):
        import numpy as np

        panel = public_data.load_eurostat_panel()
        keep = panel.groupby("geo")["year"].transform("count") >= 6
        panel = panel[keep].reset_index(drop=True)
        test = panel[panel["year"] >= 2018].reset_index(drop=True)
        train = panel[panel["year"] <= 2016].reset_index(drop=True)
        inj, labels = anomaly.inject_anomalies(test, np.ones(len(test), dtype=bool), seed=0, rate=0.15)
        self.assertEqual(len(labels), len(inj))
        self.assertGreater(int(labels.sum()), 0)
        m = anomaly.score_conformal_mad(train, inj)
        met = anomaly.metrics_at_alerts(labels, m.scores, m.alerts)
        self.assertIn("roc_auc", met)
        self.assertGreaterEqual(met["roc_auc"], 0.5)


if __name__ == "__main__":
    unittest.main()
