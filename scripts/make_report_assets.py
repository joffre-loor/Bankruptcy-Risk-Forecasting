from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from bankruptcy_forecasting.run_defaults import (
    DISTRESS_RUN_NAME,
    MAIN_RUN_NAME,
    REPORT_DIR,
    default_run_paths,
)


HIGH_RECALL_ROWS = [
    {
        "display_model": "F1-Weighted Ensemble",
        "model": "f1_weighted_ensemble",
        "threshold_strategy": "best_balanced_accuracy",
    },
    {
        "display_model": "Random Forest",
        "model": "random_forest",
        "threshold_strategy": "best_balanced_accuracy",
    },
    {
        "display_model": "Altman Proxy",
        "model": "altman_proxy",
        "threshold_strategy": "default_0_5",
    },
    {
        "display_model": "Balanced Bagged Tree",
        "model": "balanced_bagged_tree",
        "threshold_strategy": "best_balanced_accuracy",
    },
]

FULL_HIGH_RECALL_ROWS = [
    *HIGH_RECALL_ROWS,
    {
        "display_model": "Boosted Tree",
        "model": "flat_tree",
        "threshold_strategy": "best_balanced_accuracy",
    },
]

PRACTICAL_ROWS = [
    {
        "display_model": "Random Forest, top 5% risk",
        "model": "random_forest",
        "threshold_strategy": "top_5pct_risk",
    },
    {
        "display_model": "Balanced Bagged Tree, top 5% risk",
        "model": "balanced_bagged_tree",
        "threshold_strategy": "top_5pct_risk",
    },
    {
        "display_model": "Random Forest, default",
        "model": "random_forest",
        "threshold_strategy": "default_0_5",
    },
    {
        "display_model": "F1 Ensemble, top 10% risk",
        "model": "f1_weighted_ensemble",
        "threshold_strategy": "top_10pct_risk",
    },
]

DISTRESS_ROWS = [
    {
        "display_model": "Altman proxy",
        "model": "altman_proxy",
        "threshold_strategy": "best_f1",
    },
    {
        "display_model": "Boosted tree",
        "model": "flat_tree",
        "threshold_strategy": "best_f1",
    },
    {
        "display_model": "Random Forest",
        "model": "random_forest",
        "threshold_strategy": "best_f1",
    },
    {
        "display_model": "Balanced bagged tree",
        "model": "balanced_bagged_tree",
        "threshold_strategy": "best_f1",
    },
    {
        "display_model": "F1-weighted ensemble",
        "model": "f1_weighted_ensemble",
        "threshold_strategy": "best_f1",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create clean report assets for the early-warning bankruptcy project.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=default_run_paths(MAIN_RUN_NAME).output_dir,
    )
    parser.add_argument(
        "--distress-source-dir",
        type=Path,
        default=default_run_paths(DISTRESS_RUN_NAME).output_dir,
    )
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    return parser.parse_args()


def select_rows(threshold_metrics: pd.DataFrame, row_specs: list[dict[str, str]]) -> pd.DataFrame:
    rows = []
    for spec in row_specs:
        match = threshold_metrics[
            (threshold_metrics["model"] == spec["model"])
            & (threshold_metrics["threshold_strategy"] == spec["threshold_strategy"])
        ]
        if match.empty:
            raise ValueError(f"No row for {spec}")
        row = match.iloc[0].copy()
        row["display_model"] = spec["display_model"]
        rows.append(row)
    table = pd.DataFrame(rows)
    cols = [
        "display_model",
        "model",
        "threshold_strategy",
        "threshold",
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
    return table[cols]


def plot_metrics(table: pd.DataFrame, output_path: Path, title: str) -> None:
    plot_cols = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    plot_df = table[["display_model"] + plot_cols].melt(
        id_vars="display_model",
        var_name="metric",
        value_name="score",
    )
    metric_order = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    models = table["display_model"].tolist()
    colors = ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#e45756", "#72b7b2"]
    width = min(0.8 / max(len(models), 1), 0.18)
    x_positions = range(len(metric_order))

    plt.figure(figsize=(10.8, 5.8))
    for i, model in enumerate(models):
        subset = plot_df[plot_df["display_model"] == model].set_index("metric").loc[metric_order]
        shifted = [x + (i - (len(models) - 1) / 2) * width for x in x_positions]
        plt.bar(shifted, subset["score"], width=width, label=model, color=colors[i % len(colors)])
    plt.xticks(list(x_positions), labels)
    plt.ylim(0, 1)
    plt.ylabel("Score")
    plt.title(title)
    plt.legend(
        ncol=2,
        frameon=False,
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        columnspacing=1.5,
        handlelength=1.4,
    )
    plt.tight_layout(rect=[0, 0.12, 1, 1])
    plt.savefig(output_path, dpi=240, bbox_inches="tight")
    plt.close()


def plot_confusion_from_row(row: pd.Series, output_path: Path, title: str) -> None:
    matrix = [[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]]
    plt.figure(figsize=(4.8, 4.2))
    plt.imshow(matrix, cmap="Blues")
    plt.title(title)
    plt.xticks([0, 1], ["Predicted Alive", "Predicted Bankrupt"], rotation=20, ha="right")
    plt.yticks([0, 1], ["Actual Alive", "Actual Bankrupt"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(matrix[i][j]), ha="center", va="center", fontsize=12)
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(output_path, dpi=240)
    plt.close()


def main() -> None:
    args = parse_args()
    figure_dir = args.report_dir / "figures"
    table_dir = args.report_dir / "tables"
    figure_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    threshold_metrics = pd.read_csv(args.source_dir / "threshold_metrics.csv")
    high_recall = select_rows(threshold_metrics, HIGH_RECALL_ROWS)
    full_high_recall = select_rows(threshold_metrics, FULL_HIGH_RECALL_ROWS)
    practical = select_rows(threshold_metrics, PRACTICAL_ROWS)

    high_recall.to_csv(table_dir / "early_warning_top4_high_recall.csv", index=False)
    full_high_recall.to_csv(table_dir / "early_warning_full_high_recall.csv", index=False)
    practical.to_csv(table_dir / "early_warning_practical_screening.csv", index=False)

    plot_metrics(
        high_recall,
        figure_dir / "early_warning_top4_high_recall.png",
        "Early-Warning Models at High-Recall Operating Points",
    )
    plot_metrics(
        practical,
        figure_dir / "early_warning_practical_screening.png",
        "Practical Bankruptcy Watchlist Operating Points",
    )

    rf_top5 = practical[practical["display_model"] == "Random Forest, top 5% risk"].iloc[0]
    plot_confusion_from_row(
        rf_top5,
        figure_dir / "random_forest_top5_confusion.png",
        "Random Forest Top 5% Risk Confusion Matrix",
    )

    for name in ("pca_clusters.png", "meta_feature_importance.png", "optimal_model_confusion.png"):
        source = args.source_dir / name
        if source.exists():
            shutil.copy2(source, figure_dir / name)

    figures = [
        "figures/early_warning_top4_high_recall.png",
        "figures/early_warning_practical_screening.png",
        "figures/random_forest_top5_confusion.png",
    ]
    for name in ("pca_clusters.png", "meta_feature_importance.png", "optimal_model_confusion.png"):
        if (figure_dir / name).exists():
            figures.append(f"figures/{name}")

    distress_metrics_path = args.distress_source_dir / "threshold_metrics.csv"
    if distress_metrics_path.exists():
        distress_metrics = pd.read_csv(distress_metrics_path)
        distress = select_rows(distress_metrics, DISTRESS_ROWS)
        distress.to_csv(table_dir / "distress_enriched_ratio002_best_f1.csv", index=False)
        plot_metrics(
            distress,
            figure_dir / "distress_enriched_ratio002_best_f1.png",
            "Distress-Enriched Temporal Benchmark",
        )
        figures.append("figures/distress_enriched_ratio002_best_f1.png")

    summary = {
        "source_run": str(args.source_dir),
        "distress_source_run": str(args.distress_source_dir),
        "main_table": "tables/early_warning_full_high_recall.csv",
        "top4_figure_table": "tables/early_warning_top4_high_recall.csv",
        "practical_table": "tables/early_warning_practical_screening.csv",
        "distress_table": "tables/distress_enriched_ratio002_best_f1.csv",
        "figures": figures,
    }
    with (args.report_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    notes = [
        "# Early-Warning Report Assets",
        "",
        "Use this folder for the final early-warning bankruptcy forecasting report.",
        "",
        "Main table:",
        "- `tables/early_warning_full_high_recall.csv`",
        "",
        "Figure table:",
        "- `tables/early_warning_top4_high_recall.csv`",
        "",
        "Main figures:",
        "- `figures/early_warning_top4_high_recall.png`",
        "- `figures/early_warning_practical_screening.png`",
        "- `figures/random_forest_top5_confusion.png`",
        "- `figures/pca_clusters.png`",
        "- `figures/meta_feature_importance.png`",
        "- `figures/distress_enriched_ratio002_best_f1.png`",
    ]
    (args.report_dir / "README.md").write_text("\n".join(notes) + "\n", encoding="utf-8")

    print(f"Wrote report assets to {args.report_dir.resolve()}")
    display_cols = ["display_model", "accuracy", "precision", "recall", "f1", "roc_auc", "tn", "fp", "fn", "tp"]
    print("\nFull high-recall table:")
    print(full_high_recall[display_cols].round(4).to_string(index=False))
    print("\nPractical watchlist table:")
    print(practical[display_cols].round(4).to_string(index=False))
    if distress_metrics_path.exists():
        print("\nDistress-enriched table:")
        print(distress[display_cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
