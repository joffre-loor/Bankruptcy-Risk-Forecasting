from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def set_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")


def plot_metric_comparison(metrics: pd.DataFrame, output_dir: Path) -> None:
    set_style()
    cols = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"]
    plot_df = metrics[cols].reset_index().melt(id_vars="index", var_name="metric", value_name="value")
    plt.figure(figsize=(11, 5))
    sns.barplot(data=plot_df, x="metric", y="value", hue="index")
    plt.ylim(0, 1)
    plt.xlabel("")
    plt.ylabel("Score")
    plt.legend(title="Model", loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / "metric_comparison.png", dpi=200)
    plt.close()


def plot_confusion(
    y_true: np.ndarray,
    probs: np.ndarray,
    title: str,
    path: Path,
    threshold: float = 0.5,
) -> None:
    set_style()
    y_pred = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    disp = ConfusionMatrixDisplay(cm, display_labels=["Alive", "Failed"])
    disp.plot(values_format="d", cmap="Blues")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_pca_clusters(x_current: np.ndarray, clusters: np.ndarray, y: np.ndarray, output_dir: Path) -> None:
    set_style()
    coords = PCA(n_components=2, random_state=439).fit_transform(x_current)
    plot_df = pd.DataFrame(
        {
            "PC1": coords[:, 0],
            "PC2": coords[:, 1],
            "Cluster": clusters.astype(str),
            "Bankrupt": y.astype(str),
        }
    )
    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=plot_df,
        x="PC1",
        y="PC2",
        hue="Cluster",
        style="Bankrupt",
        alpha=0.65,
        s=24,
    )
    plt.title("PCA Projection of K-Means Company Archetypes")
    plt.tight_layout()
    plt.savefig(output_dir / "pca_clusters.png", dpi=200)
    plt.close()


def plot_feature_importance(names: list[str], values: np.ndarray, output_dir: Path) -> None:
    if values is None:
        return
    set_style()
    importance = pd.DataFrame({"feature": names, "importance": values})
    importance = importance.sort_values("importance", ascending=False).head(20)
    plt.figure(figsize=(8, 6))
    sns.barplot(data=importance, y="feature", x="importance", color="#3b82f6")
    plt.xlabel("Importance")
    plt.ylabel("")
    plt.title("Top Meta-Learner Feature Importances")
    plt.tight_layout()
    plt.savefig(output_dir / "meta_feature_importance.png", dpi=200)
    plt.close()
