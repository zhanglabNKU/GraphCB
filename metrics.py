from typing import Dict

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


REPORT_X100_KEYS = {
    "ACC",
    "AUC",
    "F1",
    "dSP",
    "dEO",
    "PFR",
    "PD",
    "acc",
    "auc",
    "f1",
    "dsp",
    "deo",
    "pfr",
    "pd",
}


def safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(roc_auc_score(y_true, y_prob))
    except Exception:
        return float("nan")


def fair_metric(y_pred: np.ndarray, y_true: np.ndarray, sens: np.ndarray):
    idx_s0 = sens == 0
    idx_s1 = sens == 1
    idx_s0_y1 = np.bitwise_and(idx_s0, y_true == 1)
    idx_s1_y1 = np.bitwise_and(idx_s1, y_true == 1)

    if idx_s0.sum() == 0 or idx_s1.sum() == 0:
        parity = float("nan")
    else:
        parity = abs(y_pred[idx_s0].mean() - y_pred[idx_s1].mean())

    if idx_s0_y1.sum() == 0 or idx_s1_y1.sum() == 0:
        equality = float("nan")
    else:
        equality = abs(y_pred[idx_s0_y1].mean() - y_pred[idx_s1_y1].mean())

    return float(parity), float(equality)


def summarize(y_true: np.ndarray, y_prob: np.ndarray, sens: np.ndarray, cf_prob: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(np.int64)
    y_prob = np.asarray(y_prob).reshape(-1)
    sens = np.asarray(sens).astype(np.int64)
    cf_prob = np.asarray(cf_prob)
    if cf_prob.ndim == 1:
        cf_prob = cf_prob.reshape(1, -1)
    elif cf_prob.ndim != 2:
        raise ValueError(f"cf_prob must be 1D or 2D, got shape={cf_prob.shape}")
    if cf_prob.shape[1] != y_prob.shape[0]:
        raise ValueError(
            f"cf_prob sample count {cf_prob.shape[1]} does not match y_prob {y_prob.shape[0]}"
        )

    y_pred = (y_prob >= 0.5).astype(np.int64)
    cf_pred = (cf_prob >= 0.5).astype(np.int64)
    world_pfr = np.mean(cf_pred != y_pred[None, :], axis=1)
    world_pd = np.mean(np.abs(y_prob[None, :] - cf_prob), axis=1)
    dsp, deo = fair_metric(y_pred, y_true, sens)
    out = {
        "AUC": safe_auc(y_true, y_prob),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "ACC": float(accuracy_score(y_true, y_pred)),
        "dSP": dsp,
        "dEO": deo,
        "PFR": float(np.mean(world_pfr)),
        "PD": float(np.mean(world_pd)),
    }
    for i, (pfr_value, pd_value) in enumerate(zip(world_pfr, world_pd)):
        out[f"PFR_world_{i}"] = float(pfr_value)
        out[f"PD_world_{i}"] = float(pd_value)
    return out


def metric_to_report_value(name: str, value: float, x100: bool = True) -> float:
    if value is None:
        return value
    try:
        if np.isnan(value) or np.isinf(value):
            return float(value)
    except Exception:
        return value
    if x100 and (name in REPORT_X100_KEYS or str(name).startswith("PFR@")):
        return float(value) * 100.0
    return float(value)


def format_metric(name: str, value: float, x100: bool = True) -> str:
    value = metric_to_report_value(name, value, x100=x100)
    if value is None:
        return "nan"
    try:
        if np.isnan(value) or np.isinf(value):
            return "nan"
    except Exception:
        pass
    if name in REPORT_X100_KEYS or str(name).startswith("PFR@"):
        return f"{float(value):.2f}"
    return f"{float(value):.4f}"
