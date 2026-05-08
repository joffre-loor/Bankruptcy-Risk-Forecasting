from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    y_pred = (probabilities >= threshold).astype(int)
    metrics = {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = roc_auc_score(y_true, probabilities)
    else:
        metrics["roc_auc"] = float("nan")
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics.update({"tn": tn, "fp": fp, "fn": fn, "tp": tp})
    return {k: float(v) for k, v in metrics.items()}


def tune_thresholds(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    if len(np.unique(y_true)) < 2:
        quantile_90 = float(np.quantile(probabilities, 0.90))
        quantile_95 = float(np.quantile(probabilities, 0.95))
        return {
            "default_0_5": 0.5,
            "best_f1": quantile_90,
            "best_balanced_accuracy": quantile_90,
            "high_recall_precision_0.08": quantile_90,
            "high_recall_precision_0.2": quantile_95,
            "high_recall_precision_0.5": quantile_95,
            "top_5pct_risk": quantile_95,
            "top_10pct_risk": quantile_90,
        }
    candidates = np.unique(np.quantile(probabilities, np.linspace(0.01, 0.99, 199)))
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], candidates)))
    rows = []
    for threshold in candidates:
        y_pred = (probabilities >= threshold).astype(int)
        rows.append(
            {
                "threshold": float(threshold),
                "f1": f1_score(y_true, y_pred, zero_division=0),
                "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
            }
        )
    table = pd.DataFrame(rows)
    best_f1 = table.sort_values(["f1", "balanced_accuracy"], ascending=False).iloc[0]
    best_balanced = table.sort_values(["balanced_accuracy", "f1"], ascending=False).iloc[0]
    tuned = {
        "default_0_5": 0.5,
        "best_f1": float(best_f1["threshold"]),
        "best_balanced_accuracy": float(best_balanced["threshold"]),
    }
    for min_precision in (0.08, 0.20, 0.50):
        feasible = table[table["precision"] >= min_precision]
        if feasible.empty:
            high_recall = table.sort_values(["precision", "recall"], ascending=False).iloc[0]
        else:
            high_recall = feasible.sort_values(["recall", "f1"], ascending=False).iloc[0]
        tuned[f"high_recall_precision_{min_precision:g}"] = float(high_recall["threshold"])
    for flagged_rate in (0.05, 0.10):
        tuned[f"top_{int(flagged_rate * 100)}pct_risk"] = float(
            np.quantile(probabilities, 1.0 - flagged_rate)
        )
    return tuned


def validation_f1_weighted_ensemble(
    y_val: np.ndarray,
    model_probabilities: dict[str, tuple[np.ndarray, np.ndarray]],
    model_names: list[str],
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    raw_weights = {}
    for name in model_names:
        val_probs, _ = model_probabilities[name]
        threshold = tune_thresholds(y_val, val_probs)["best_f1"]
        val_pred = (val_probs >= threshold).astype(int)
        raw_weights[name] = max(float(f1_score(y_val, val_pred, zero_division=0)), 1e-9)
    total = sum(raw_weights.values())
    if total <= 1e-8:
        equal_weight = 1.0 / len(model_names)
        weights = {name: equal_weight for name in model_names}
        val_ensemble = sum(model_probabilities[name][0] * weights[name] for name in model_names)
        test_ensemble = sum(model_probabilities[name][1] * weights[name] for name in model_names)
        return val_ensemble, test_ensemble, weights
    weights = {name: weight / total for name, weight in raw_weights.items()}
    val_ensemble = sum(model_probabilities[name][0] * weights[name] for name in model_names)
    test_ensemble = sum(model_probabilities[name][1] * weights[name] for name in model_names)
    return val_ensemble, test_ensemble, weights


def write_metrics(metrics: dict[str, dict[str, float]], output_dir: Path) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    table = pd.DataFrame(metrics).T.sort_values(
        ["f1", "balanced_accuracy", "recall"],
        ascending=False,
    )
    table.to_csv(output_dir / "metrics.csv")
    return table
