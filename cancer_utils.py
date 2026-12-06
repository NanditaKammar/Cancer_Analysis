"""Shared helpers for the Breast Cancer Wisconsin notebooks.

Keeps data loading, column renaming, model evaluation and the small
survival-analysis routines in one place so both notebooks stay short.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import cross_validate

DATA_DIR = Path(__file__).resolve().parent / "data"

# Scoring used everywhere. "average_precision" is PR-AUC, which is more
# informative than ROC-AUC when the positive class is rare.
SCORING = {
    "accuracy": "accuracy",
    # zero_division=0: a model that never predicts the positive class gets
    # precision 0 instead of a warning (happens for the baseline)
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def rename_features(columns):
    """radius1 -> radius_mean, radius2 -> radius_se, radius3 -> radius_worst.

    In the UCI files the suffix 1/2/3 means mean / standard error / worst
    (mean of the three largest values). Naming them explicitly stops us from
    comparing a mean with a standard error by accident.
    """
    suffix = {"1": "mean", "2": "se", "3": "worst"}
    out = []
    for c in columns:
        m = re.fullmatch(r"(.+?)([123])", c)
        out.append(f"{m.group(1)}_{suffix[m.group(2)]}" if m else c)
    return out


def _from_sklearn_diagnostic() -> pd.DataFrame:
    """Offline fallback: scikit-learn ships the same 569-row diagnostic data."""
    from sklearn.datasets import load_breast_cancer

    bunch = load_breast_cancer(as_frame=True)
    df = bunch.data.copy()
    cols = []
    for c in df.columns:
        c = c.replace("concave points", "concave_points").replace(
            "fractal dimension", "fractal_dimension"
        )
        if c.startswith("mean "):
            cols.append(c[5:] + "_mean")
        elif c.startswith("worst "):
            cols.append(c[6:] + "_worst")
        else:  # "radius error"
            cols.append(c.replace(" error", "_se"))
    df.columns = cols
    # sklearn codes 0 = malignant, 1 = benign
    df["Diagnosis"] = np.where(bunch.target == 0, "M", "B")
    return df


def _fetch_uci(uci_id: int) -> pd.DataFrame:
    from ucimlrepo import fetch_ucirepo

    ds = fetch_ucirepo(id=uci_id)
    df = pd.concat([ds.data.features, ds.data.targets], axis=1)
    df.columns = rename_features(df.columns)
    return df


def _load_cached(uci_id: int, filename: str, fallback=None) -> pd.DataFrame:
    """Load from data/<filename>; download from UCI the first time and cache."""
    path = DATA_DIR / filename
    if path.exists():
        return pd.read_csv(path)
    try:
        df = _fetch_uci(uci_id)
        source = f"UCI repository (id={uci_id})"
    except Exception as err:  # no internet, ucimlrepo missing, ...
        if fallback is None:
            raise RuntimeError(
                f"Could not download UCI dataset {uci_id} ({err}). Connect to the "
                f"internet once, or save the CSV from the UCI site as {path}."
            ) from err
        df = fallback()
        source = "scikit-learn's bundled copy (offline fallback)"
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Loaded from {source}; cached to {path.relative_to(path.parent.parent)}")
    return df


def load_diagnostic() -> pd.DataFrame:
    """569 tumours, 30 features, Diagnosis = M (malignant) / B (benign)."""
    return _load_cached(17, "wdbc_diagnostic.csv", fallback=_from_sklearn_diagnostic)


def load_prognostic() -> pd.DataFrame:
    """198 patients, Time + 32 features, Outcome = R (recurred) / N (did not)."""
    return _load_cached(16, "wpbc_prognostic.csv")


# ---------------------------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------------------------
def cv_table(models: dict, X, y, cv) -> pd.DataFrame:
    """Cross-validate every model and return a 'mean ± std' table.

    Every model is a Pipeline, so imputation / scaling are re-fitted inside
    each training fold and never see the validation fold (no leakage).
    """
    rows, raw = {}, {}
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=cv, scoring=SCORING, n_jobs=-1,
                                error_score="raise")
        raw[name] = {m: scores[f"test_{m}"] for m in SCORING}
        rows[name] = {
            m: f"{scores[f'test_{m}'].mean():.3f} ± {scores[f'test_{m}'].std():.3f}"
            for m in SCORING
        }
    table = pd.DataFrame(rows).T
    table.columns = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
    table.attrs["raw"] = raw
    return table


def threshold_for_recall(y_true, y_prob, target_recall: float) -> float:
    """Highest probability threshold that still reaches the target recall."""
    y_true = np.asarray(y_true)
    for t in np.sort(np.unique(y_prob))[::-1]:
        if (y_prob[y_true == 1] >= t).mean() >= target_recall:
            return float(t)
    return 0.0


# ---------------------------------------------------------------------------
# Survival analysis (no extra packages needed)
# ---------------------------------------------------------------------------
def kaplan_meier(time, event):
    """Kaplan-Meier estimate. Returns (times, survival) as step-function points."""
    time, event = np.asarray(time, float), np.asarray(event, int)
    times = np.unique(time[event == 1])
    surv, s = [], 1.0
    for t in times:
        at_risk = (time >= t).sum()
        events = ((time == t) & (event == 1)).sum()
        s *= 1 - events / at_risk
        surv.append(s)
    return np.concatenate([[0.0], times]), np.concatenate([[1.0], surv])


def logrank_test(time, event, group):
    """Multi-group log-rank test. Returns (chi-square statistic, p-value)."""
    time, event, group = np.asarray(time, float), np.asarray(event, int), np.asarray(group)
    labels = np.unique(group)
    k = len(labels)
    O_minus_E = np.zeros(k)
    V = np.zeros((k, k))
    for t in np.unique(time[event == 1]):
        at_risk = time >= t
        n = at_risk.sum()
        d = ((time == t) & (event == 1)).sum()
        n_g = np.array([(at_risk & (group == g)).sum() for g in labels])
        d_g = np.array([((time == t) & (event == 1) & (group == g)).sum() for g in labels])
        O_minus_E += d_g - d * n_g / n
        if n > 1:
            f = d * (n - d) / (n - 1)
            V += f * (np.diag(n_g / n) - np.outer(n_g, n_g) / n**2)
    # drop one group: the full covariance matrix is singular
    stat = float(O_minus_E[:-1] @ np.linalg.pinv(V[:-1, :-1]) @ O_minus_E[:-1])
    return stat, float(stats.chi2.sf(stat, k - 1))


def cox_ph(df: pd.DataFrame, duration_col: str, event_col: str, l2: float = 0.0):
    """Cox proportional-hazards model (Breslow ties), fitted by Newton-Raphson.

    Returns a table with hazard ratios, 95% confidence intervals and p-values,
    plus Harrell's concordance index. ``l2`` adds a small ridge penalty for
    stability with correlated covariates (0 = standard Cox model).
    """
    X = df.drop(columns=[duration_col, event_col]).to_numpy(float)
    t = df[duration_col].to_numpy(float)
    e = df[event_col].to_numpy(int)
    n, p = X.shape
    beta = np.zeros(p)
    event_times = np.unique(t[e == 1])
    for _ in range(100):
        eta = X @ beta
        w = np.exp(eta - eta.max())
        grad, hess = -l2 * beta, -l2 * np.eye(p)
        for s in event_times:
            risk = t >= s
            dead = (t == s) & (e == 1)
            d = dead.sum()
            W = w[risk].sum()
            mu = (w[risk, None] * X[risk]).sum(0) / W
            second = (w[risk, None, None] * X[risk, :, None] * X[risk, None, :]).sum(0) / W
            grad += X[dead].sum(0) - d * mu
            hess -= d * (second - np.outer(mu, mu))
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.abs(step).max() < 1e-9:
            break
    se = np.sqrt(np.diag(np.linalg.inv(-hess)))
    z = beta / se
    table = pd.DataFrame({
        "coef": beta,
        "hazard_ratio": np.exp(beta),
        "HR_lower_95": np.exp(beta - 1.96 * se),
        "HR_upper_95": np.exp(beta + 1.96 * se),
        "p_value": 2 * stats.norm.sf(np.abs(z)),
    }, index=df.drop(columns=[duration_col, event_col]).columns)
    return table, concordance_index(t, X @ beta, e)


def concordance_index(time, risk_score, event) -> float:
    """Harrell's C: share of comparable pairs where the higher-risk patient
    had the event first (0.5 = random, 1 = perfect)."""
    time, risk_score, event = map(np.asarray, (time, risk_score, event))
    conc = ties = total = 0
    for i in np.where(event == 1)[0]:
        later = time > time[i]
        total += later.sum()
        conc += (risk_score[i] > risk_score[later]).sum()
        ties += (risk_score[i] == risk_score[later]).sum()
    return float((conc + 0.5 * ties) / total)


def l1_logistic(**kwargs):
    """L1-penalised LogisticRegression that works on old and new scikit-learn
    (the `penalty` argument was deprecated in 1.8)."""
    import sklearn
    from sklearn.linear_model import LogisticRegression

    major, minor = (int(v) for v in sklearn.__version__.split(".")[:2])
    if (major, minor) >= (1, 8):
        return LogisticRegression(l1_ratio=1, solver="liblinear", **kwargs)
    return LogisticRegression(penalty="l1", solver="liblinear", **kwargs)
