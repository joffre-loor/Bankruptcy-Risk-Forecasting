from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from bankruptcy_forecasting.config import PipelineConfig
from bankruptcy_forecasting.data import (
    apply_feature_selection,
    altman_proxy_score,
    balance_alive_companies,
    cap_training_negatives_per_company,
    feature_profile_by_class,
    load_bankruptcy_data,
    prepare_data,
    select_top_features,
    temporal_summary_feature_names,
    temporal_summary_features,
    training_window_summary,
    undersample_training_windows,
    write_preprocessing_diagnostics,
)
from bankruptcy_forecasting.error_analysis import write_error_analysis
from bankruptcy_forecasting.evaluation import (
    classification_metrics,
    tune_thresholds,
    validation_f1_weighted_ensemble,
    write_metrics,
)
from bankruptcy_forecasting.features import (
    FEATURE_DESCRIPTIONS,
    FEATURE_FULL_DESCRIPTIONS,
    readable_feature_names,
)
from bankruptcy_forecasting.models import (
    balanced_sample_weights,
    fit_balanced_bagged_trees,
    fit_interpretable_forest,
    fit_kmeans,
    make_random_forest_classifier,
    make_tree_classifier,
    positive_class_probability,
)
from bankruptcy_forecasting.plots import (
    plot_confusion,
    plot_feature_importance,
    plot_metric_comparison,
    plot_pca_clusters,
)
from bankruptcy_forecasting.run_defaults import (
    DEFAULT_DATA_PATH,
    DEFAULT_RANDOM_STATE,
    DISTRESS_RUN_NAME,
    MAIN_RUN_NAME,
    default_run_paths,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the leakage-controlled bankruptcy forecasting pipeline."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument(
        "--distress-enriched",
        action="store_true",
        help="Run the distress-enriched benchmark from the report.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional artifact folder name. Defaults to the report run name.",
    )
    parser.add_argument("--max-companies", type=int, default=None)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> PipelineConfig:
    run_name = args.run_name or (
        DISTRESS_RUN_NAME if args.distress_enriched else MAIN_RUN_NAME
    )
    paths = default_run_paths(run_name)
    alive_company_ratio = 0.02 if args.distress_enriched else None
    train_negative_company_cap = None if args.distress_enriched else 1

    return PipelineConfig(
        data_path=args.data,
        output_dir=paths.output_dir,
        model_dir=paths.model_dir,
        processed_dir=paths.processed_dir,
        train_negative_company_cap=train_negative_company_cap,
        alive_company_ratio=alive_company_ratio,
        max_companies=args.max_companies,
        random_state=args.random_state,
    )


def main() -> None:
    args = parse_args()
    config = build_config(args)

    config.processed_dir.mkdir(parents=True, exist_ok=True)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.model_dir.mkdir(parents=True, exist_ok=True)

    df = load_bankruptcy_data(str(config.data_path), max_companies=config.max_companies)
    df, alive_sampling_summary = balance_alive_companies(
        df,
        config.alive_company_ratio,
        config.random_state,
    )
    if alive_sampling_summary is not None:
        pd.DataFrame([alive_sampling_summary]).to_csv(
            config.output_dir / "alive_company_sampling_summary.csv",
            index=False,
        )
    write_preprocessing_diagnostics(df, config.output_dir)
    prepared = prepare_data(
        df,
        window_size=config.window_size,
        test_size=config.test_size,
        validation_size=config.validation_size,
        random_state=config.random_state,
        split_strategy=config.split_strategy,
        train_end_year=config.train_end_year,
        validation_end_year=config.validation_end_year,
    )
    prepared.train_df.to_csv(config.processed_dir / "train.csv", index=False)
    prepared.val_df.to_csv(config.processed_dir / "validation.csv", index=False)
    prepared.test_df.to_csv(config.processed_dir / "test.csv", index=False)

    selected_features, feature_scores = select_top_features(
        prepared.x_train_current,
        prepared.y_train,
        prepared.feature_cols,
        config.top_features,
        method=config.feature_selection_method,
        correlation_threshold=config.correlation_threshold,
    )
    feature_scores.to_csv(config.output_dir / "feature_selection_scores.csv", index=False)
    prepared = apply_feature_selection(prepared, selected_features)
    feature_profile_by_class(
        prepared.x_train_current,
        prepared.y_train,
        prepared.feature_cols,
    ).to_csv(config.output_dir / "bankrupt_feature_profile.csv", index=False)
    sampling_summary = [training_window_summary(prepared, "before_sampling")]
    prepared = cap_training_negatives_per_company(
        prepared,
        max_negative_windows_per_company=config.train_negative_company_cap,
    )
    prepared = undersample_training_windows(
        prepared,
        negative_ratio=config.train_negative_ratio,
        random_state=config.random_state,
    )
    sampling_summary.append(training_window_summary(prepared, "after_sampling"))
    pd.DataFrame(sampling_summary).to_csv(config.output_dir / "training_sampling_summary.csv", index=False)

    kmeans = fit_kmeans(prepared.x_train_current, config.n_clusters, config.random_state)
    train_clusters = kmeans.predict(prepared.x_train_current)
    test_clusters = kmeans.predict(prepared.x_test_current)

    x_train_tabular = temporal_summary_features(prepared.x_train_seq)
    x_val_tabular = temporal_summary_features(prepared.x_val_seq)
    x_test_tabular = temporal_summary_features(prepared.x_test_seq)
    tabular_feature_names = temporal_summary_feature_names(prepared.feature_cols)

    flat_tree = make_tree_classifier(config.random_state)
    flat_tree.fit(
        x_train_tabular,
        prepared.y_train,
        sample_weight=balanced_sample_weights(prepared.y_train),
    )
    flat_tree_val_probs = positive_class_probability(flat_tree, x_val_tabular)
    flat_tree_probs = positive_class_probability(flat_tree, x_test_tabular)

    random_forest = make_random_forest_classifier(config.random_state)
    random_forest.fit(x_train_tabular, prepared.y_train)
    random_forest_val_probs = positive_class_probability(random_forest, x_val_tabular)
    random_forest_probs = positive_class_probability(random_forest, x_test_tabular)

    balanced_bagged_tree = fit_balanced_bagged_trees(
        x_train_tabular,
        prepared.y_train,
        n_estimators=config.bagging_estimators,
        negative_ratio=config.bagging_negative_ratio,
        random_state=config.random_state,
    )
    balanced_bagged_val_probs = positive_class_probability(balanced_bagged_tree, x_val_tabular)
    balanced_bagged_probs = positive_class_probability(balanced_bagged_tree, x_test_tabular)

    meta_feature_names = tabular_feature_names
    x_importance_fit = np.vstack([x_train_tabular, x_val_tabular])
    y_importance_fit = np.concatenate([prepared.y_train, prepared.y_val])

    forest_for_importance = fit_interpretable_forest(
        x_importance_fit,
        y_importance_fit,
        config.random_state,
    )
    readable_meta_feature_names = readable_feature_names(meta_feature_names)

    altman_scores = altman_proxy_score(prepared.raw_test_current)
    altman_probs = 1.0 - 1.0 / (1.0 + np.exp(-np.clip(altman_scores - 1.81, -40, 40)))
    altman_val_scores = altman_proxy_score(prepared.raw_val_current)
    altman_val_probs = 1.0 - 1.0 / (1.0 + np.exp(-np.clip(altman_val_scores - 1.81, -40, 40)))

    model_probabilities = {
        "altman_proxy": (altman_val_probs, altman_probs),
        "flat_tree": (flat_tree_val_probs, flat_tree_probs),
        "random_forest": (random_forest_val_probs, random_forest_probs),
        "balanced_bagged_tree": (balanced_bagged_val_probs, balanced_bagged_probs),
    }
    ensemble_members = [
        "flat_tree",
        "random_forest",
        "balanced_bagged_tree",
    ]
    ensemble_val_probs, ensemble_probs, ensemble_weights = validation_f1_weighted_ensemble(
        prepared.y_val,
        model_probabilities,
        ensemble_members,
    )
    model_probabilities["f1_weighted_ensemble"] = (ensemble_val_probs, ensemble_probs)
    thresholds = {
        name: tune_thresholds(prepared.y_val, val_probs)
        for name, (val_probs, _) in model_probabilities.items()
    }
    threshold_rows = []
    validation_threshold_rows = []
    metrics = {}
    for name, (val_probs, test_probs) in model_probabilities.items():
        default_metrics = classification_metrics(
            prepared.y_test,
            test_probs,
            threshold=thresholds[name]["default_0_5"],
        )
        metrics[name] = default_metrics
        for strategy, threshold in thresholds[name].items():
            validation_row = classification_metrics(prepared.y_val, val_probs, threshold=threshold)
            validation_row["model"] = name
            validation_row["threshold_strategy"] = strategy
            validation_threshold_rows.append(validation_row)

            row = classification_metrics(prepared.y_test, test_probs, threshold=threshold)
            row["model"] = name
            row["threshold_strategy"] = strategy
            threshold_rows.append(row)

    validation_threshold_table = pd.DataFrame(validation_threshold_rows)
    validation_threshold_table.to_csv(
        config.output_dir / "validation_threshold_metrics.csv",
        index=False,
    )
    optimal_validation = validation_threshold_table.sort_values(
        ["f1", "balanced_accuracy", "recall", "precision", "roc_auc"],
        ascending=False,
    ).iloc[0]
    optimal_model_name = str(optimal_validation["model"])
    optimal_strategy = str(optimal_validation["threshold_strategy"])
    optimal_threshold = float(optimal_validation["threshold"])
    optimal_test_metrics = classification_metrics(
        prepared.y_test,
        model_probabilities[optimal_model_name][1],
        threshold=optimal_threshold,
    )
    optimal_summary = {
        "selection_split": "validation",
        "selection_objective": "maximize F1, then balanced accuracy, recall, precision, ROC-AUC",
        "model": optimal_model_name,
        "threshold_strategy": optimal_strategy,
        "threshold": optimal_threshold,
        "validation_metrics": {
            key: float(optimal_validation[key])
            for key in [
                "accuracy",
                "balanced_accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "tn",
                "fp",
                "fn",
                "tp",
            ]
        },
        "test_metrics": optimal_test_metrics,
    }
    with (config.output_dir / "optimal_model.json").open("w", encoding="utf-8") as f:
        json.dump(optimal_summary, f, indent=2)
    pd.DataFrame([optimal_test_metrics], index=[optimal_model_name]).to_csv(
        config.output_dir / "optimal_model_metrics.csv"
    )

    metrics_table = write_metrics(metrics, config.output_dir)
    pd.DataFrame(threshold_rows).to_csv(config.output_dir / "threshold_metrics.csv", index=False)
    with (config.output_dir / "thresholds.json").open("w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=2)
    with (config.output_dir / "ensemble_weights.json").open("w", encoding="utf-8") as f:
        json.dump(ensemble_weights, f, indent=2)

    predictions = prepared.test_meta.copy()
    predictions["y_true"] = prepared.y_test
    predictions["altman_proxy"] = altman_probs
    predictions["flat_tree"] = flat_tree_probs
    predictions["random_forest"] = random_forest_probs
    predictions["balanced_bagged_tree"] = balanced_bagged_probs
    predictions["f1_weighted_ensemble"] = ensemble_probs
    predictions["optimal_model"] = optimal_model_name
    predictions["optimal_threshold"] = optimal_threshold
    predictions["optimal_probability"] = model_probabilities[optimal_model_name][1]
    predictions["optimal_prediction"] = (
        predictions["optimal_probability"] >= optimal_threshold
    ).astype(int)
    predictions["cluster"] = test_clusters
    predictions.to_csv(config.output_dir / "test_predictions.csv", index=False)

    write_error_analysis(
        output_dir=config.output_dir,
        model_name="optimal_model",
        meta=prepared.test_meta,
        y_true=prepared.y_test,
        probabilities=model_probabilities[optimal_model_name][1],
        threshold=optimal_threshold,
        clusters=test_clusters,
        x_train_current=prepared.x_train_current,
        y_train=prepared.y_train,
        x_test_current=prepared.x_test_current,
        raw_test_current=prepared.raw_test_current,
        feature_cols=prepared.feature_cols,
        all_model_probabilities={
            name: test_probs for name, (_, test_probs) in model_probabilities.items()
        },
    )

    cluster_summary = pd.DataFrame(
        {
            "cluster": train_clusters,
            "bankrupt": prepared.y_train,
        }
    ).groupby("cluster").agg(size=("bankrupt", "size"), bankruptcy_rate=("bankrupt", "mean"))
    cluster_summary.to_csv(config.output_dir / "cluster_summary.csv")

    plot_metric_comparison(metrics_table, config.output_dir)
    plot_confusion(
        prepared.y_test,
        model_probabilities[optimal_model_name][1],
        "Validation-Selected Optimal Model Confusion Matrix",
        config.output_dir / "optimal_model_confusion.png",
        threshold=optimal_threshold,
    )
    plot_pca_clusters(prepared.x_train_current, train_clusters, prepared.y_train, config.output_dir)
    plot_feature_importance(
        readable_meta_feature_names,
        forest_for_importance.feature_importances_,
        config.output_dir,
    )

    joblib.dump(
        {
            "config": config,
            "imputer": prepared.imputer,
            "clip_lower": prepared.clip_lower,
            "clip_upper": prepared.clip_upper,
            "scaler": prepared.scaler,
            "kmeans": kmeans,
            "flat_tree": flat_tree,
            "random_forest": random_forest,
            "balanced_bagged_tree": balanced_bagged_tree,
            "importance_forest": forest_for_importance,
            "feature_cols": prepared.feature_cols,
            "tabular_feature_names": tabular_feature_names,
            "feature_descriptions": FEATURE_DESCRIPTIONS,
            "feature_full_descriptions": FEATURE_FULL_DESCRIPTIONS,
            "meta_feature_names": meta_feature_names,
            "readable_meta_feature_names": readable_meta_feature_names,
            "ensemble_weights": ensemble_weights,
            "optimal_model_name": optimal_model_name,
            "optimal_threshold": optimal_threshold,
            "optimal_threshold_strategy": optimal_strategy,
        },
        config.model_dir / "sklearn_artifacts.joblib",
    )

    with (config.output_dir / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "data_path": str(config.data_path),
                "window_size": config.window_size,
                "n_clusters": config.n_clusters,
                "split_strategy": config.split_strategy,
                "train_end_year": config.train_end_year,
                "validation_end_year": config.validation_end_year,
                "top_features": config.top_features,
                "feature_selection_method": config.feature_selection_method,
                "correlation_threshold": config.correlation_threshold,
                "train_negative_ratio": config.train_negative_ratio,
                "train_negative_company_cap": config.train_negative_company_cap,
                "alive_company_ratio": config.alive_company_ratio,
                "bagging_estimators": config.bagging_estimators,
                "bagging_negative_ratio": config.bagging_negative_ratio,
                "max_companies": config.max_companies,
                "random_state": config.random_state,
            },
            f,
            indent=2,
        )

    print(metrics_table.round(4).to_string())
    print(f"\nWrote outputs to {config.output_dir.resolve()}")
    print(f"Wrote models to {config.model_dir.resolve()}")


if __name__ == "__main__":
    main()
