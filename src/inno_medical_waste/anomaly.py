"""Waste-stream anomaly / compliance scoring methods and evaluation helpers."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass
class ScoreResult:
    name: str
    scores: np.ndarray  # higher = more anomalous
    alerts: np.ndarray  # boolean


def _mad(x: np.ndarray) -> float:
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    return float(mad) if mad and mad > 0 else 1e-9


def inject_anomalies(panel: pd.DataFrame, mask: np.ndarray, seed: int = 0, rate: float = 0.12) -> tuple[pd.DataFrame, np.ndarray]:
    """Inject controlled anomalies into rows selected by mask; return copy + labels."""
    rng = np.random.default_rng(seed)
    out = panel.copy()
    idx = np.flatnonzero(mask)
    n_inj = max(1, int(round(rate * len(idx))))
    chosen = rng.choice(idx, size=min(n_inj, len(idx)), replace=False)
    labels = np.zeros(len(out), dtype=int)
    for i in chosen:
        kind = int(rng.integers(0, 3))
        if kind == 0 and pd.notna(out.at[i, "tonnes"]):
            out.at[i, "tonnes"] = float(out.at[i, "tonnes"]) * float(rng.uniform(3.5, 6.0))
            if "kg_hab" in out.columns and pd.notna(out.at[i, "kg_hab"]):
                out.at[i, "kg_hab"] = float(out.at[i, "kg_hab"]) * float(rng.uniform(3.5, 6.0))
        elif kind == 1:
            out.at[i, "tonnes"] = float(rng.uniform(0.0, 1.0))
            if "kg_hab" in out.columns:
                out.at[i, "kg_hab"] = float(rng.uniform(0.0, 0.01))
        else:
            out.at[i, "tonnes"] = np.nan
            if "kg_hab" in out.columns:
                out.at[i, "kg_hab"] = np.nan
            out.at[i, "missing_tonnes"] = 1
        if "log_tonnes" in out.columns:
            out.at[i, "log_tonnes"] = np.log1p(0.0 if pd.isna(out.at[i, "tonnes"]) else max(float(out.at[i, "tonnes"]), 0.0))
        labels[i] = 1
    # recompute yoy after injection within each geo
    if "geo" in out.columns and "log_tonnes" in out.columns:
        out = out.sort_values(["geo", "year"]).reset_index(drop=True)
        # realign labels to new index by original key
        key = panel[["geo", "year"]].copy()
        key["lab"] = labels
        out = out.merge(key, on=["geo", "year"], how="left")
        labels = out["lab"].fillna(0).astype(int).to_numpy()
        out = out.drop(columns=["lab"])
        out["yoy_log"] = out.groupby("geo")["log_tonnes"].diff()
        out["missing_tonnes"] = out["tonnes"].isna().astype(int)
    return out, labels


def inject_site_anomalies(sites: pd.DataFrame, seed: int = 0, rate: float = 0.10) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    out = sites.copy()
    n = len(out)
    n_inj = max(1, int(round(rate * n)))
    chosen = rng.choice(n, size=n_inj, replace=False)
    labels = np.zeros(n, dtype=int)
    for i in chosen:
        kind = int(rng.integers(0, 3))
        if kind == 0:
            out.at[i, "intensity_t_per_1000m2"] = float(out.at[i, "intensity_t_per_1000m2"]) * float(rng.uniform(4.0, 8.0))
            out.at[i, "clinical_t"] = float(out.at[i, "clinical_t"]) * float(rng.uniform(4.0, 8.0))
        elif kind == 1:
            out.at[i, "intensity_t_per_1000m2"] = 0.0
            out.at[i, "clinical_t"] = 0.0
            out.at[i, "zero_clinical"] = 1
        else:
            # absurd cost per tonne
            out.at[i, "cost_per_t"] = float(rng.uniform(5000, 50000))
        labels[i] = 1
    return out, labels


def score_zscore_yoy(train: pd.DataFrame, test: pd.DataFrame, z_thr: float = 3.0) -> ScoreResult:
    stats = train.groupby("geo")["yoy_log"].agg(["mean", "std"]).rename(columns={"mean": "mu", "std": "sd"})
    m = test.merge(stats, on="geo", how="left")
    sd = m["sd"].replace(0, np.nan).fillna(m["sd"].median() if m["sd"].notna().any() else 1.0)
    mu = m["mu"].fillna(0.0)
    z = (m["yoy_log"] - mu) / sd.replace(0, 1e-9)
    # missing tonnes are anomalous
    score = np.abs(z.fillna(0.0)).to_numpy()
    score = np.where(m["missing_tonnes"].to_numpy() == 1, np.maximum(score, z_thr + 1.0), score)
    alerts = score >= z_thr
    return ScoreResult("zscore_yoy", score, alerts)


def score_peer_iqr(train: pd.DataFrame, test: pd.DataFrame, k: float = 1.5) -> ScoreResult:
    # year-specific peer fences on kg_hab from train years pooled by relative year rank is weak;
    # use overall train distribution of kg_hab + residual vs geo median.
    train_med = train.groupby("geo")["kg_hab"].median()
    q1, q3 = train["kg_hab"].quantile([0.25, 0.75])
    iqr = float(q3 - q1) if pd.notna(q3) and pd.notna(q1) else 1.0
    lo, hi = float(q1 - k * iqr), float(q3 + k * iqr)
    med = test["geo"].map(train_med)
    resid = (test["kg_hab"] - med).abs()
    score = resid.fillna(0.0).to_numpy()
    # boost missing / outside global fences
    outside = ((test["kg_hab"] < lo) | (test["kg_hab"] > hi) | test["kg_hab"].isna()).to_numpy()
    score = np.where(outside, np.maximum(score, (iqr + 1e-9) * (k + 1)), score)
    alerts = outside | (resid.fillna(0) > k * _mad(train["kg_hab"].dropna().to_numpy()) * 3)
    return ScoreResult("peer_iqr", score, alerts.astype(bool))


def score_isolation_forest(train: pd.DataFrame, test: pd.DataFrame, seed: int = 0) -> ScoreResult:
    feats = ["kg_hab", "yoy_log", "haz_share", "missing_tonnes"]
    for c in feats:
        if c not in train.columns:
            train = train.copy()
            train[c] = 0.0
        if c not in test.columns:
            test = test.copy()
            test[c] = 0.0
    Xtr = train[feats].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
    Xte = test[feats].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
    clf = IsolationForest(n_estimators=200, contamination=0.08, random_state=seed)
    clf.fit(Xtr)
    # decision_function: higher = more normal; invert
    score = -clf.decision_function(Xte)
    alerts = clf.predict(Xte) == -1
    return ScoreResult("isolation_forest", score, alerts)


def score_conformal_mad(train: pd.DataFrame, test: pd.DataFrame, target_fpr: float = 0.05) -> ScoreResult:
    """Proposed: geo-wise MAD residual on yoy_log + missingness, conformal threshold for target FPR."""
    stats = train.groupby("geo")["yoy_log"].agg(lambda s: (np.nanmedian(s), _mad(s.to_numpy()))).apply(pd.Series)
    stats.columns = ["med", "mad"]
    m = test.merge(stats, on="geo", how="left")
    med = m["med"].fillna(0.0)
    mad = m["mad"].fillna(stats["mad"].median() if len(stats) else 1e-9).replace(0, 1e-9)
    resid = ((m["yoy_log"].fillna(0.0) - med).abs() / mad).to_numpy()
    resid = np.where(m["missing_tonnes"].to_numpy() == 1, resid + 10.0, resid)
    # calibrate threshold on train residuals for target FPR
    tr = train.merge(stats, on="geo", how="left")
    tmad = tr["mad"].fillna(1e-9).replace(0, 1e-9)
    tmed = tr["med"].fillna(0.0)
    tres = ((tr["yoy_log"].fillna(0.0) - tmed).abs() / tmad).to_numpy()
    tres = np.where(tr["missing_tonnes"].to_numpy() == 1, tres + 10.0, tres)
    thr = float(np.nanquantile(tres, 1.0 - target_fpr)) if len(tres) else 3.0
    alerts = resid >= thr
    return ScoreResult("conformal_mad", resid, alerts)


def score_sites_methods(train: pd.DataFrame, test: pd.DataFrame, seed: int = 0, target_fpr: float = 0.05) -> list[ScoreResult]:
    """Site-level scoring using intensity + cost features; train provides peer distribution."""
    feats = ["intensity_t_per_1000m2", "cost_per_t", "zero_clinical"]
    tr = train.copy()
    te = test.copy()
    for c in feats:
        tr[c] = pd.to_numeric(tr.get(c), errors="coerce")
        te[c] = pd.to_numeric(te.get(c), errors="coerce")

    # zscore intensity vs region peers in train
    reg_stats = tr.groupby("region")["intensity_t_per_1000m2"].agg(["median", "std"])
    m = te.merge(reg_stats, left_on="region", right_index=True, how="left")
    sd = m["std"].replace(0, np.nan).fillna(tr["intensity_t_per_1000m2"].std() or 1.0)
    z = ((m["intensity_t_per_1000m2"] - m["median"]) / sd.replace(0, 1e-9)).abs().fillna(0.0).to_numpy()
    z = np.where(te["zero_clinical"].to_numpy() == 1, np.maximum(z, 4.0), z)
    zscore = ScoreResult("zscore_intensity", z, z >= 3.0)

    # IQR on intensity
    q1, q3 = tr["intensity_t_per_1000m2"].quantile([0.25, 0.75])
    iqr = float(q3 - q1) or 1.0
    lo, hi = float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)
    outside = ((te["intensity_t_per_1000m2"] < lo) | (te["intensity_t_per_1000m2"] > hi) | te["intensity_t_per_1000m2"].isna()).to_numpy()
    iqr_score = np.abs(te["intensity_t_per_1000m2"].fillna(hi + iqr) - float(tr["intensity_t_per_1000m2"].median())).to_numpy()
    peer_iqr = ScoreResult("peer_iqr", iqr_score, outside)

    # Isolation forest
    Xtr = tr[feats].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
    Xte = te[feats].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
    clf = IsolationForest(n_estimators=200, contamination=0.08, random_state=seed)
    clf.fit(Xtr)
    if_score = -clf.decision_function(Xte)
    iforest = ScoreResult("isolation_forest", if_score, clf.predict(Xte) == -1)

    # conformal MAD on intensity
    med = float(np.nanmedian(tr["intensity_t_per_1000m2"]))
    mad = _mad(tr["intensity_t_per_1000m2"].dropna().to_numpy())
    tres = np.abs(tr["intensity_t_per_1000m2"].fillna(med) - med) / mad
    thr = float(np.nanquantile(tres, 1.0 - target_fpr))
    resid = np.abs(te["intensity_t_per_1000m2"].fillna(med) - med) / mad
    resid = np.where(te["zero_clinical"].to_numpy() == 1, resid + 5.0, resid)
    # also flag extreme cost_per_t
    cmed = float(np.nanmedian(tr["cost_per_t"]))
    cmad = _mad(tr["cost_per_t"].dropna().to_numpy())
    cresid = np.abs(te["cost_per_t"].fillna(cmed) - cmed) / cmad
    resid = np.maximum(resid, cresid * 0.5)
    conformal = ScoreResult("conformal_mad", resid, resid >= thr)

    return [zscore, peer_iqr, iforest, conformal]


def metrics_at_alerts(y_true: np.ndarray, scores: np.ndarray, alerts: np.ndarray) -> dict:
    y = y_true.astype(int)
    a = alerts.astype(bool)
    tp = int(((a) & (y == 1)).sum())
    fp = int(((a) & (y == 0)).sum())
    fn = int(((~a) & (y == 1)).sum())
    tn = int(((~a) & (y == 0)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    out = {
        "precision": prec,
        "recall": rec,
        "fpr": fpr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n_alerts": int(a.sum()),
        "n_pos": int(y.sum()),
    }
    if len(np.unique(y)) > 1:
        try:
            out["roc_auc"] = float(roc_auc_score(y, scores))
        except ValueError:
            out["roc_auc"] = float("nan")
        try:
            out["average_precision"] = float(average_precision_score(y, scores))
        except ValueError:
            out["average_precision"] = float("nan")
    else:
        out["roc_auc"] = float("nan")
        out["average_precision"] = float("nan")
    return out
