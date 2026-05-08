from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight


def make_tree_classifier(random_state: int):
    return HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.04,
        l2_regularization=0.01,
        random_state=random_state,
    )


def make_random_forest_classifier(random_state: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=20,
        class_weight="balanced",
        n_jobs=1,
        random_state=random_state,
    )


def fit_kmeans(x_current: np.ndarray, n_clusters: int, random_state: int) -> KMeans:
    model = KMeans(n_clusters=n_clusters, n_init=25, random_state=random_state)
    model.fit(x_current)
    return model


def class_weight_dict(y: np.ndarray) -> dict[int, float]:
    classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return {int(label): float(weight) for label, weight in zip(classes, weights)}


def balanced_sample_weights(y: np.ndarray) -> np.ndarray:
    weights = class_weight_dict(y)
    return np.asarray([weights[int(label)] for label in y], dtype=float)


def positive_class_probability(model, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return model.predict(x).astype(float)


@dataclass
class BalancedBaggedTrees:
    models: list[object]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        probs = np.column_stack([model.predict_proba(x)[:, 1] for model in self.models])
        positive = probs.mean(axis=1)
        return np.column_stack([1.0 - positive, positive])


def fit_balanced_bagged_trees(
    x_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int,
    negative_ratio: float,
    random_state: int,
) -> BalancedBaggedTrees:
    positives = np.flatnonzero(y_train == 1)
    negatives = np.flatnonzero(y_train == 0)
    if len(positives) == 0 or len(negatives) == 0:
        model = make_tree_classifier(random_state)
        model.fit(x_train, y_train)
        return BalancedBaggedTrees(models=[model])

    rng = np.random.default_rng(random_state)
    keep_negatives = min(len(negatives), int(np.ceil(len(positives) * negative_ratio)))
    models = []
    for i in range(n_estimators):
        sampled_negatives = rng.choice(negatives, size=keep_negatives, replace=False)
        keep = np.concatenate([positives, sampled_negatives])
        rng.shuffle(keep)
        model = make_tree_classifier(random_state + 10_000 + i)
        model.fit(x_train[keep], y_train[keep])
        models.append(model)
    return BalancedBaggedTrees(models=models)


def fit_interpretable_forest(x_train: np.ndarray, y_train: np.ndarray, random_state: int):
    model = RandomForestClassifier(
        n_estimators=250,
        min_samples_leaf=5,
        class_weight="balanced",
        n_jobs=1,
        random_state=random_state,
    )
    model.fit(x_train, y_train)
    return model
