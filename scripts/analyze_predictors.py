from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from bankruptcy_forecasting.data import (
    cap_training_negatives_per_company,
    load_bankruptcy_data,
    prepare_data,
    select_top_features,
    temporal_summary_features,
    training_window_summary,
    univariate_feature_significance,
)
from bankruptcy_forecasting.evaluation import classification_metrics, tune_thresholds
from bankruptcy_forecasting.features import FEATURE_DESCRIPTIONS
from bankruptcy_forecasting.models import balanced_sample_weights
from bankruptcy_forecasting.run_defaults import (
    DEFAULT_DATA_PATH,
    DEFAULT_RANDOM_STATE,
    DIAGNOSTIC_DIR,
)


FEATURE_PRESETS = {
    "raw_pvalue_core3": ["X6", "X8", "X15"],
    "finance_core10": ["X8", "X15", "X3", "X1", "X17", "X7", "X13", "X10", "X14", "X6"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze linear, nonlinear, temporal, and interaction predictor strength."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DIAGNOSTIC_DIR)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    return parser.parse_args()


def positive_probability(model, x: np.ndarray) -> np.ndarray:
    return model.predict_proba(x)[:, 1]


def safe_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, probs))


def safe_ap(y_true: np.ndarray, probs: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, probs))


def fit_logistic(x_train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
    model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="liblinear",
        random_state=439,
    )
    model.fit(x_train, y_train)
    return model


def fit_tree(x_train: np.ndarray, y_train: np.ndarray, random_state: int) -> DecisionTreeClassifier:
    model = DecisionTreeClassifier(
        max_depth=3,
        min_samples_leaf=35,
        class_weight="balanced",
        random_state=random_state,
    )
    model.fit(x_train, y_train)
    return model


def fit_boosted_tree(
    x_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        max_iter=180,
        learning_rate=0.04,
        max_leaf_nodes=15,
        min_samples_leaf=25,
        l2_regularization=0.03,
        random_state=random_state,
    )
    model.fit(
        x_train,
        y_train,
        sample_weight=balanced_sample_weights(y_train),
    )
    return model


def feature_set_indices(feature_cols: list[str], names: list[str]) -> list[int]:
    missing = [name for name in names if name not in feature_cols]
    if missing:
        raise ValueError(f"Missing expected features: {missing}")
    return [feature_cols.index(name) for name in names]


def temporal_subset(x_seq: np.ndarray, indices: list[int]) -> np.ndarray:
    return temporal_summary_features(x_seq[:, :, indices])


def score_univariate_forms(
    prepared,
    significance: pd.DataFrame,
    random_state: int,
) -> pd.DataFrame:
    sig = significance.set_index("feature")
    rows = []
    for i, feature in enumerate(prepared.feature_cols):
        current_train = prepared.x_train_current[:, [i]]
        current_val = prepared.x_val_current[:, [i]]
        current_test = prepared.x_test_current[:, [i]]
        temporal_train = temporal_subset(prepared.x_train_seq, [i])
        temporal_val = temporal_subset(prepared.x_val_seq, [i])
        temporal_test = temporal_subset(prepared.x_test_seq, [i])

        linear_current = fit_logistic(current_train, prepared.y_train)
        tree_current = fit_tree(current_train, prepared.y_train, random_state)
        linear_temporal = fit_logistic(temporal_train, prepared.y_train)
        tree_temporal = fit_boosted_tree(temporal_train, prepared.y_train, random_state)

        linear_current_val = positive_probability(linear_current, current_val)
        tree_current_val = positive_probability(tree_current, current_val)
        linear_temporal_val = positive_probability(linear_temporal, temporal_val)
        tree_temporal_val = positive_probability(tree_temporal, temporal_val)

        row = {
            "feature": feature,
            "description": FEATURE_DESCRIPTIONS.get(feature, feature),
            "mannwhitney_q_value": sig.loc[feature, "mannwhitney_q_value"],
            "standardized_mean_difference": sig.loc[feature, "standardized_mean_difference"],
            "linear_current_val_auc": safe_auc(prepared.y_val, linear_current_val),
            "tree_current_val_auc": safe_auc(prepared.y_val, tree_current_val),
            "linear_temporal_val_auc": safe_auc(prepared.y_val, linear_temporal_val),
            "tree_temporal_val_auc": safe_auc(prepared.y_val, tree_temporal_val),
            "tree_temporal_val_ap": safe_ap(prepared.y_val, tree_temporal_val),
            "tree_temporal_test_auc": safe_auc(
                prepared.y_test,
                positive_probability(tree_temporal, temporal_test),
            ),
            "tree_temporal_test_ap": safe_ap(
                prepared.y_test,
                positive_probability(tree_temporal, temporal_test),
            ),
        }
        row["current_nonlinearity_gain"] = (
            row["tree_current_val_auc"] - row["linear_current_val_auc"]
        )
        row["temporal_gain_over_current_tree"] = (
            row["tree_temporal_val_auc"] - row["tree_current_val_auc"]
        )
        row["temporal_gain_over_current_linear"] = (
            row["linear_temporal_val_auc"] - row["linear_current_val_auc"]
        )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["tree_temporal_val_auc", "tree_temporal_val_ap"],
        ascending=False,
    )


def score_pairwise_interactions(
    prepared,
    ranked_features: list[str],
    random_state: int,
) -> pd.DataFrame:
    rows = []
    feature_to_idx = {feature: i for i, feature in enumerate(prepared.feature_cols)}
    for left, right in itertools.combinations(ranked_features, 2):
        indices = [feature_to_idx[left], feature_to_idx[right]]
        x_train = prepared.x_train_current[:, indices]
        x_val = prepared.x_val_current[:, indices]
        x_test = prepared.x_test_current[:, indices]
        product_train = np.column_stack([x_train, x_train[:, 0] * x_train[:, 1]])
        product_val = np.column_stack([x_val, x_val[:, 0] * x_val[:, 1]])

        additive = fit_logistic(x_train, prepared.y_train)
        product_logit = fit_logistic(product_train, prepared.y_train)
        nonlinear = fit_boosted_tree(x_train, prepared.y_train, random_state)

        additive_val = positive_probability(additive, x_val)
        product_val_probs = positive_probability(product_logit, product_val)
        nonlinear_val = positive_probability(nonlinear, x_val)
        nonlinear_test = positive_probability(nonlinear, x_test)
        additive_auc = safe_auc(prepared.y_val, additive_val)
        product_auc = safe_auc(prepared.y_val, product_val_probs)
        nonlinear_auc = safe_auc(prepared.y_val, nonlinear_val)
        rows.append(
            {
                "feature_1": left,
                "feature_2": right,
                "additive_logistic_val_auc": additive_auc,
                "product_logistic_val_auc": product_auc,
                "nonlinear_tree_val_auc": nonlinear_auc,
                "product_interaction_gain": product_auc - additive_auc,
                "nonlinear_interaction_gain": nonlinear_auc - additive_auc,
                "nonlinear_tree_val_ap": safe_ap(prepared.y_val, nonlinear_val),
                "nonlinear_tree_test_auc": safe_auc(prepared.y_test, nonlinear_test),
                "nonlinear_tree_test_ap": safe_ap(prepared.y_test, nonlinear_test),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["nonlinear_interaction_gain", "nonlinear_tree_val_auc"],
        ascending=False,
    )


def evaluate_model_family(
    prepared,
    feature_sets: dict[str, list[str]],
    random_state: int,
) -> pd.DataFrame:
    rows = []
    for set_name, names in feature_sets.items():
        indices = feature_set_indices(prepared.feature_cols, names)
        x_train_current = prepared.x_train_current[:, indices]
        x_val_current = prepared.x_val_current[:, indices]
        x_test_current = prepared.x_test_current[:, indices]
        x_train_temporal = temporal_subset(prepared.x_train_seq, indices)
        x_val_temporal = temporal_subset(prepared.x_val_seq, indices)
        x_test_temporal = temporal_subset(prepared.x_test_seq, indices)

        models = {
            "linear_current": (
                fit_logistic(x_train_current, prepared.y_train),
                x_val_current,
                x_test_current,
            ),
            "linear_temporal": (
                fit_logistic(x_train_temporal, prepared.y_train),
                x_val_temporal,
                x_test_temporal,
            ),
            "boosted_tree_temporal": (
                fit_boosted_tree(x_train_temporal, prepared.y_train, random_state),
                x_val_temporal,
                x_test_temporal,
            ),
            "random_forest_temporal": (
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=10,
                    min_samples_leaf=20,
                    class_weight="balanced",
                    n_jobs=1,
                    random_state=random_state,
                ).fit(x_train_temporal, prepared.y_train),
                x_val_temporal,
                x_test_temporal,
            ),
        }

        for model_name, (model, x_val, x_test) in models.items():
            val_probs = positive_probability(model, x_val)
            test_probs = positive_probability(model, x_test)
            thresholds = tune_thresholds(prepared.y_val, val_probs)
            best_threshold = thresholds["best_f1"]
            row = classification_metrics(prepared.y_test, test_probs, best_threshold)
            row.update(
                {
                    "feature_set": set_name,
                    "model": model_name,
                    "base_feature_count": len(names),
                    "input_feature_count": int(x_test.shape[1]),
                    "threshold_strategy": "validation_best_f1",
                    "validation_auc": safe_auc(prepared.y_val, val_probs),
                    "validation_ap": safe_ap(prepared.y_val, val_probs),
                    "test_ap": safe_ap(prepared.y_test, test_probs),
                }
            )
            rows.append(row)
    return pd.DataFrame(rows).sort_values(
        ["f1", "roc_auc", "recall"],
        ascending=False,
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    window_size = 5
    train_end_year = 2011
    validation_end_year = 2014
    train_negative_company_cap = 1
    top_auto_features = 12
    pair_top_n = 10

    df = load_bankruptcy_data(str(args.data))
    prepared = prepare_data(
        df,
        window_size=window_size,
        test_size=0.2,
        validation_size=0.2,
        random_state=args.random_state,
        split_strategy="temporal",
        train_end_year=train_end_year,
        validation_end_year=validation_end_year,
    )

    significance = univariate_feature_significance(
        prepared.x_train_current,
        prepared.y_train,
        prepared.feature_cols,
    )
    significance.sort_values(
        ["p_value_selection_score", "abs_standardized_mean_difference"],
        ascending=False,
    ).to_csv(args.output_dir / "feature_significance.csv", index=False)

    selected_auto, _ = select_top_features(
        prepared.x_train_current,
        prepared.y_train,
        prepared.feature_cols,
        top_auto_features,
        method="ensemble",
        correlation_threshold=None,
    )
    selected_pvalue5, _ = select_top_features(
        prepared.x_train_current,
        prepared.y_train,
        prepared.feature_cols,
        5,
        method="p_value",
        correlation_threshold=None,
    )

    sampling_summary = [training_window_summary(prepared, "before_sampling")]
    prepared = cap_training_negatives_per_company(
        prepared,
        max_negative_windows_per_company=train_negative_company_cap,
    )
    sampling_summary.append(training_window_summary(prepared, "after_sampling"))
    pd.DataFrame(sampling_summary).to_csv(args.output_dir / "training_sampling_summary.csv", index=False)

    univariate = score_univariate_forms(prepared, significance, args.random_state)
    univariate.to_csv(args.output_dir / "univariate_nonlinearity.csv", index=False)

    top_ranked = (
        significance.sort_values(
            ["p_value_selection_score", "abs_standardized_mean_difference"],
            ascending=False,
        )["feature"]
        .head(pair_top_n)
        .tolist()
    )
    pairwise = score_pairwise_interactions(prepared, top_ranked, args.random_state)
    pairwise.to_csv(args.output_dir / "pairwise_interactions.csv", index=False)

    feature_sets = {
        "raw_pvalue_core3": FEATURE_PRESETS["raw_pvalue_core3"],
        "pvalue_top5": [prepared.feature_cols[i] for i in selected_pvalue5.tolist()],
        "finance_core10": FEATURE_PRESETS["finance_core10"],
        "auto_top12": [prepared.feature_cols[i] for i in selected_auto.tolist()],
    }
    family = evaluate_model_family(prepared, feature_sets, args.random_state)
    family.to_csv(args.output_dir / "model_family_ablation.csv", index=False)

    with (args.output_dir / "diagnostic_summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "feature_sets": feature_sets,
                "top_univariate_temporal_tree_features": univariate.head(10)[
                    [
                        "feature",
                        "description",
                        "tree_temporal_val_auc",
                        "tree_temporal_test_auc",
                        "temporal_gain_over_current_tree",
                        "current_nonlinearity_gain",
                    ]
                ].to_dict(orient="records"),
                "top_pairwise_interactions": pairwise.head(10).to_dict(orient="records"),
                "top_model_family_rows": family.head(10).to_dict(orient="records"),
            },
            f,
            indent=2,
        )

    print("\nTop univariate nonlinear/temporal predictors:")
    print(
        univariate[
            [
                "feature",
                "tree_temporal_val_auc",
                "tree_temporal_test_auc",
                "temporal_gain_over_current_tree",
                "current_nonlinearity_gain",
            ]
        ]
        .head(10)
        .round(4)
        .to_string(index=False)
    )
    print("\nTop pairwise nonlinear interaction gains:")
    print(
        pairwise[
            [
                "feature_1",
                "feature_2",
                "additive_logistic_val_auc",
                "nonlinear_tree_val_auc",
                "nonlinear_interaction_gain",
                "nonlinear_tree_test_auc",
            ]
        ]
        .head(10)
        .round(4)
        .to_string(index=False)
    )
    print("\nModel family ablation:")
    print(
        family[
            [
                "feature_set",
                "model",
                "input_feature_count",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "validation_auc",
            ]
        ]
        .head(12)
        .round(4)
        .to_string(index=False)
    )
    print(f"\nWrote predictor diagnostics to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
