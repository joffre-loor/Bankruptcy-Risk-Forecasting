from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from bankruptcy_forecasting.features import readable_feature_names


def confusion_labels(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> np.ndarray:
    y_pred = (probabilities >= threshold).astype(int)
    labels = np.empty(len(y_true), dtype=object)
    labels[(y_true == 1) & (y_pred == 1)] = "TP"
    labels[(y_true == 0) & (y_pred == 1)] = "FP"
    labels[(y_true == 1) & (y_pred == 0)] = "FN"
    labels[(y_true == 0) & (y_pred == 0)] = "TN"
    return labels


def _top_feature_text(
    contributions: np.ndarray,
    feature_names: list[str],
    top_n: int,
    largest: bool,
) -> str:
    order = np.argsort(contributions)
    if largest:
        order = order[::-1]
    selected = order[:top_n]
    parts = [f"{feature_names[i]} ({contributions[i]:+.2f})" for i in selected]
    return "; ".join(parts)


def write_error_analysis(
    output_dir: Path,
    model_name: str,
    meta: pd.DataFrame,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    clusters: np.ndarray,
    x_train_current: np.ndarray,
    y_train: np.ndarray,
    x_test_current: np.ndarray,
    raw_test_current: pd.DataFrame,
    feature_cols: list[str],
    all_model_probabilities: dict[str, np.ndarray],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    y_pred = (probabilities >= threshold).astype(int)
    labels = confusion_labels(y_true, probabilities, threshold)

    alive_mean = x_train_current[y_train == 0].mean(axis=0)
    bankrupt_mean = x_train_current[y_train == 1].mean(axis=0)
    direction = bankrupt_mean - alive_mean
    risk_contrib = (x_test_current - alive_mean) * direction
    readable = readable_feature_names(feature_cols)

    analysis = meta.copy()
    analysis["y_true"] = y_true
    analysis["y_pred"] = y_pred
    analysis["confusion_type"] = labels
    analysis[f"{model_name}_probability"] = probabilities
    analysis["cluster"] = clusters

    for name, probs in all_model_probabilities.items():
        analysis[f"{name}_probability"] = probs

    analysis["top_bankrupt_like_features"] = [
        _top_feature_text(row, readable, top_n=4, largest=True) for row in risk_contrib
    ]
    analysis["top_alive_like_features"] = [
        _top_feature_text(row, readable, top_n=4, largest=False) for row in risk_contrib
    ]

    for feature in feature_cols:
        if feature in raw_test_current.columns:
            analysis[f"raw_{feature}"] = raw_test_current[feature].to_numpy()

    analysis.to_csv(output_dir / f"error_analysis_{model_name}.csv", index=False)

    summary = (
        analysis.groupby("confusion_type")
        .agg(
            count=("confusion_type", "size"),
            mean_probability=(f"{model_name}_probability", "mean"),
            median_probability=(f"{model_name}_probability", "median"),
            min_probability=(f"{model_name}_probability", "min"),
            max_probability=(f"{model_name}_probability", "max"),
        )
        .reset_index()
    )
    summary.to_csv(output_dir / f"error_group_summary_{model_name}.csv", index=False)

    cluster_summary = (
        analysis.groupby(["confusion_type", "cluster"])
        .size()
        .reset_index(name="count")
        .sort_values(["confusion_type", "count"], ascending=[True, False])
    )
    cluster_summary.to_csv(output_dir / f"error_cluster_summary_{model_name}.csv", index=False)

    profile_rows = []
    for group in ("TP", "FP", "FN", "TN"):
        mask = labels == group
        if not mask.any():
            continue
        group_mean = x_test_current[mask].mean(axis=0)
        group_risk = risk_contrib[mask].mean(axis=0)
        for i, feature in enumerate(feature_cols):
            profile_rows.append(
                {
                    "confusion_type": group,
                    "feature": feature,
                    "readable_feature": readable[i],
                    "group_mean_scaled": group_mean[i],
                    "train_alive_mean_scaled": alive_mean[i],
                    "train_bankrupt_mean_scaled": bankrupt_mean[i],
                    "bankrupt_minus_alive_scaled": direction[i],
                    "mean_bankrupt_like_contribution": group_risk[i],
                }
            )
    pd.DataFrame(profile_rows).sort_values(
        ["confusion_type", "mean_bankrupt_like_contribution"],
        ascending=[True, False],
    ).to_csv(output_dir / f"error_feature_profile_{model_name}.csv", index=False)

    examples = []
    sort_rules = {
        "TP": (False, "highest-risk true bankrupt examples"),
        "FP": (False, "highest-risk false alarms"),
        "FN": (True, "lowest-risk missed bankrupt examples"),
        "TN": (True, "lowest-risk true alive examples"),
    }
    for group, (ascending, reason) in sort_rules.items():
        subset = analysis[analysis["confusion_type"] == group].copy()
        subset = subset.sort_values(f"{model_name}_probability", ascending=ascending).head(20)
        subset["example_reason"] = reason
        examples.append(subset)
    pd.concat(examples, ignore_index=True).to_csv(
        output_dir / f"error_examples_{model_name}.csv",
        index=False,
    )
