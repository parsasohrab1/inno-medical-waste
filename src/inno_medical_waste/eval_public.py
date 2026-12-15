"""Maturity level 5 evaluation on real public healthcare-waste data."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import anomaly, public_data

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def _bootstrap_ci(y: np.ndarray, scores: np.ndarray, metric: str = "roc_auc", n: int = 400, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    vals = []
    idx = np.arange(len(y))
    for _ in range(n):
        b = rng.choice(idx, size=len(idx), replace=True)
        if len(np.unique(y[b])) < 2:
            continue
        m = anomaly.metrics_at_alerts(y[b], scores[b], scores[b] >= np.quantile(scores[b], 0.9))
        vals.append(m.get(metric, np.nan))
    vals = [v for v in vals if v == v]
    if not vals:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    return {
        "mean": float(np.mean(vals)),
        "lo": float(np.quantile(vals, 0.025)),
        "hi": float(np.quantile(vals, 0.975)),
    }


def run_eurostat_eval(seed: int = 0) -> dict:
    panel = public_data.load_eurostat_panel()
    # Require geos with enough history
    counts = panel.groupby("geo")["year"].nunique()
    keep = counts[counts >= 6].index
    panel = panel[panel["geo"].isin(keep)].copy().reset_index(drop=True)

    train = panel[panel["year"] <= 2016].copy().reset_index(drop=True)
    calib = panel[(panel["year"] >= 2014) & (panel["year"] <= 2016)].copy().reset_index(drop=True)
    test_base = panel[panel["year"] >= 2018].copy().reset_index(drop=True)

    test, labels = anomaly.inject_anomalies(test_base, np.ones(len(test_base), dtype=bool), seed=seed, rate=0.15)

    methods = [
        anomaly.score_zscore_yoy(train, test),
        anomaly.score_peer_iqr(train, test),
        anomaly.score_isolation_forest(train, test, seed=seed),
        anomaly.score_conformal_mad(calib if len(calib) else train, test, target_fpr=0.05),
    ]
    method_metrics = {}
    for m in methods:
        met = anomaly.metrics_at_alerts(labels, m.scores, m.alerts)
        met["roc_auc_bootstrap"] = _bootstrap_ci(labels, m.scores, "roc_auc", seed=seed + 1)
        met["ap_bootstrap"] = _bootstrap_ci(labels, m.scores, "average_precision", seed=seed + 2)
        method_metrics[m.name] = met

    # leave-one-geo-out peer check on clean (no injection) last year intensity proxy kg_hab
    last_year = int(panel["year"].max())
    loo = []
    last = panel[panel["year"] == last_year].dropna(subset=["kg_hab"]).copy()
    for geo in last["geo"].unique():
        peers = last[last["geo"] != geo]["kg_hab"]
        val = float(last.loc[last["geo"] == geo, "kg_hab"].iloc[0])
        med = float(peers.median())
        mad = anomaly._mad(peers.to_numpy())
        loo.append({"geo": geo, "kg_hab": val, "peer_mad_z": abs(val - med) / mad})
    loo_df = pd.DataFrame(loo)

    return {
        "split": {
            "train_years": "<=2016",
            "calib_years": "2014-2016",
            "test_years": ">=2018",
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "n_injected": int(labels.sum()),
            "n_geos": int(panel["geo"].nunique()),
        },
        "methods": method_metrics,
        "loo_peer_summary": {
            "year": last_year,
            "n": int(len(loo_df)),
            "mad_z_p50": float(loo_df["peer_mad_z"].median()) if len(loo_df) else None,
            "mad_z_p95": float(loo_df["peer_mad_z"].quantile(0.95)) if len(loo_df) else None,
        },
        "_objects": {"panel": panel, "test": test, "labels": labels, "methods": methods, "loo": loo_df},
    }


def run_eric_external(seed: int = 1) -> dict:
    sites = public_data.load_eric_sites()
    # Hold out one commissioning region as external test; train on the rest
    regions = sites["region"].dropna().unique().tolist()
    regions = sorted(regions)
    if not regions:
        raise RuntimeError("ERIC sites have no region labels")
    # pick a mid-size region for external hold-out
    sizes = sites.groupby("region").size().sort_values()
    ext_region = sizes.index[len(sizes) // 2]
    train = sites[sites["region"] != ext_region].copy().reset_index(drop=True)
    test_base = sites[sites["region"] == ext_region].copy().reset_index(drop=True)
    test, labels = anomaly.inject_site_anomalies(test_base, seed=seed, rate=0.12)
    methods = anomaly.score_sites_methods(train, test, seed=seed, target_fpr=0.05)
    method_metrics = {}
    for m in methods:
        met = anomaly.metrics_at_alerts(labels, m.scores, m.alerts)
        met["roc_auc_bootstrap"] = _bootstrap_ci(labels, m.scores, "roc_auc", seed=seed + 3)
        method_metrics[m.name] = met
    return {
        "external_region": str(ext_region),
        "n_train_sites": int(len(train)),
        "n_test_sites": int(len(test)),
        "n_injected": int(labels.sum()),
        "methods": method_metrics,
        "intensity_summary": {
            "train_median": float(train["intensity_t_per_1000m2"].median()),
            "test_median": float(test_base["intensity_t_per_1000m2"].median()),
            "train_p95": float(train["intensity_t_per_1000m2"].quantile(0.95)),
        },
        "_objects": {"sites": sites, "test": test, "labels": labels, "methods": methods, "train": train},
    }


def make_figures(euro: dict, eric: dict) -> list[str]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    paths = []
    panel = euro["_objects"]["panel"]

    # Fig 1: Eurostat kg/hab time series for selected geos
    fig, ax = plt.subplots(figsize=(8, 4.5))
    geos = ["DE", "FR", "IT", "ES", "PL", "NL", "SE", "AT"]
    for g in geos:
        sub = panel[panel["geo"] == g].dropna(subset=["kg_hab"])
        if len(sub):
            ax.plot(sub["year"], sub["kg_hab"], marker="o", ms=3, label=g)
    ax.set_xlabel("Year")
    ax.set_ylabel("Healthcare waste (kg per capita)")
    ax.set_title("Eurostat W05 healthcare & biological waste")
    ax.legend(ncol=4, fontsize=8, frameon=False)
    ax.grid(True, alpha=0.3)
    p = FIGURES / "fig1_eurostat_kg_hab_timeseries.png"
    fig.tight_layout()
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(str(p.relative_to(ROOT)))

    # Fig 2: method comparison AUROC / AP on Eurostat held-out injections
    fig, ax = plt.subplots(figsize=(7.5, 4))
    names = list(euro["methods"].keys())
    aucs = [euro["methods"][n]["roc_auc"] for n in names]
    aps = [euro["methods"][n]["average_precision"] for n in names]
    x = np.arange(len(names))
    ax.bar(x - 0.18, aucs, width=0.36, label="ROC-AUC")
    ax.bar(x + 0.18, aps, width=0.36, label="Average precision")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Eurostat held-out injected-anomaly detection")
    ax.legend(frameon=False)
    ax.grid(True, axis="y", alpha=0.3)
    p = FIGURES / "fig2_eurostat_method_comparison.png"
    fig.tight_layout()
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(str(p.relative_to(ROOT)))

    # Fig 3: ERIC intensity distribution
    sites = eric["_objects"]["sites"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    vals = sites["intensity_t_per_1000m2"].clip(upper=sites["intensity_t_per_1000m2"].quantile(0.99))
    ax.hist(vals.dropna(), bins=40, color="#2c6e49", alpha=0.85)
    ax.set_xlabel("Clinical waste intensity (t / 1000 m² occupied)")
    ax.set_ylabel("NHS sites (ERIC 2022/23)")
    ax.set_title("External dataset: site clinical-waste intensity")
    ax.grid(True, axis="y", alpha=0.3)
    p = FIGURES / "fig3_eric_intensity_hist.png"
    fig.tight_layout()
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(str(p.relative_to(ROOT)))

    # Fig 4: ERIC external method comparison
    fig, ax = plt.subplots(figsize=(7.5, 4))
    names = list(eric["methods"].keys())
    aucs = [eric["methods"][n]["roc_auc"] for n in names]
    recalls = [eric["methods"][n]["recall"] for n in names]
    x = np.arange(len(names))
    ax.bar(x - 0.18, aucs, width=0.36, label="ROC-AUC")
    ax.bar(x + 0.18, recalls, width=0.36, label="Recall@alerts")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"ERIC external region hold-out ({eric['external_region']})")
    ax.legend(frameon=False)
    ax.grid(True, axis="y", alpha=0.3)
    p = FIGURES / "fig4_eric_method_comparison.png"
    fig.tight_layout()
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(str(p.relative_to(ROOT)))

    # Fig 5: graphical abstract style — pipeline overview numbers
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.axis("off")
    best_e = max(euro["methods"].items(), key=lambda kv: (kv[1]["roc_auc"] if kv[1]["roc_auc"] == kv[1]["roc_auc"] else -1))
    best_r = max(eric["methods"].items(), key=lambda kv: (kv[1]["roc_auc"] if kv[1]["roc_auc"] == kv[1]["roc_auc"] else -1))
    text = (
        "Hospital waste compliance scoring — public-data validation\n"
        f"Eurostat W05 panel: {euro['split']['n_geos']} countries · held-out ≥2018\n"
        f"Best Eurostat method: {best_e[0]}  ROC-AUC={best_e[1]['roc_auc']:.3f}\n"
        f"ERIC sites: {eric['n_train_sites']}+{eric['n_test_sites']} · external region {eric['external_region']}\n"
        f"Best ERIC method: {best_r[0]}  ROC-AUC={best_r[1]['roc_auc']:.3f}\n"
        "Not a hospital deployment · software methods study"
    )
    ax.text(0.02, 0.55, text, va="center", ha="left", fontsize=11, family="DejaVu Sans")
    p = FIGURES / "fig5_graphical_abstract.png"
    fig.tight_layout()
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(str(p.relative_to(ROOT)))

    return paths


def run_all(seed: int = 0, download: bool = True) -> dict:
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    manifest = public_data.download_all(force=False) if download else json.loads((public_data.RAW / "manifest.json").read_text())
    processed = public_data.write_processed()
    euro = run_eurostat_eval(seed=seed)
    eric = run_eric_external(seed=seed + 7)
    fig_paths = make_figures(euro, eric)

    # strip non-serializable
    euro_out = {k: v for k, v in euro.items() if k != "_objects"}
    eric_out = {k: v for k, v in eric.items() if k != "_objects"}

    best_euro = max(euro_out["methods"].items(), key=lambda kv: kv[1]["roc_auc"] if kv[1]["roc_auc"] == kv[1]["roc_auc"] else -1)
    best_eric = max(eric_out["methods"].items(), key=lambda kv: kv[1]["roc_auc"] if kv[1]["roc_auc"] == kv[1]["roc_auc"] else -1)

    results = {
        "package": "inno_medical_waste",
        "maturity_level": 5,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_s": round(time.time() - t0, 3),
        "claim_limits": [
            "Software methods study on public aggregate statistics — not a hospital deployment.",
            "No closed-loop waste control, no clinical decision support, no regulatory certification claim.",
            "Injected anomalies evaluate detector sensitivity on real baselines; they are not field-observed violations.",
            "ERIC is a single reporting year; temporal generalization beyond Eurostat panel is not claimed.",
        ],
        "data": {
            "manifest": {k: v for k, v in manifest.items() if k != "files"} | {"files": manifest.get("files", {})},
            "processed": processed,
        },
        "eurostat_holdout": euro_out,
        "eric_external": eric_out,
        "headline": {
            "eurostat_best_method": best_euro[0],
            "eurostat_roc_auc": best_euro[1]["roc_auc"],
            "eurostat_average_precision": best_euro[1]["average_precision"],
            "eurostat_recall": best_euro[1]["recall"],
            "eurostat_precision": best_euro[1]["precision"],
            "eric_best_method": best_eric[0],
            "eric_roc_auc": best_eric[1]["roc_auc"],
            "eric_recall": best_eric[1]["recall"],
            "eric_precision": best_eric[1]["precision"],
        },
        "figures": fig_paths,
        "reproduce": "PYTHONPATH=src python -m inno_medical_waste maturity5",
    }
    def _clean(o):
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_clean(v) for v in o]
        if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
            return None
        return o

    results = _clean(results)
    out_path = RESULTS / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    (ROOT / "docs" / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
