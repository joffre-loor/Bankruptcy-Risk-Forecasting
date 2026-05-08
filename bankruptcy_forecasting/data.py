from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from bankruptcy_forecasting.features import FEATURE_DESCRIPTIONS


ID_COL = "company_name"
YEAR_COL = "year"
LABEL_COL = "status_label"
TARGET_COL = "bankrupt"
EVENT_LABEL_COL = "event_label"


@dataclass
class PreparedData:
    feature_cols: list[str]
    x_train_seq: np.ndarray
    x_val_seq: np.ndarray
    x_test_seq: np.ndarray
    x_train_current: np.ndarray
    x_val_current: np.ndarray
    x_test_current: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    train_meta: pd.DataFrame
    val_meta: pd.DataFrame
    test_meta: pd.DataFrame
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    scaler: StandardScaler
    imputer: SimpleImputer
    clip_lower: np.ndarray
    clip_upper: np.ndarray
    raw_val_current: pd.DataFrame
    raw_test_current: pd.DataFrame


def load_bankruptcy_data(path: str, max_companies: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {ID_COL, YEAR_COL, LABEL_COL}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.copy()
    status = df[LABEL_COL].str.lower()
    status_mapped = status.map({"alive": 0, "failed": 1})
    if status_mapped.isna().any():
        labels = sorted(df.loc[status_mapped.isna(), LABEL_COL].unique())
        raise ValueError(f"Unknown status labels: {labels}")

    df[YEAR_COL] = pd.to_numeric(df[YEAR_COL], errors="raise").astype(int)
    df["eventually_failed"] = status_mapped.astype(int)
    df[TARGET_COL] = 0
    failed_companies = df.loc[df["eventually_failed"] == 1, ID_COL].unique()
    if len(failed_companies) > 0:
        failed_last_idx = (
            df[df[ID_COL].isin(failed_companies)]
            .sort_values([ID_COL, YEAR_COL])
            .groupby(ID_COL)
            .tail(1)
            .index
        )
        df.loc[failed_last_idx, TARGET_COL] = 1
    df[EVENT_LABEL_COL] = np.where(df[TARGET_COL] == 1, "bankrupt_event", "alive_or_prebankruptcy")

    base_cols = [c for c in df.columns if c.startswith("X") and c[1:].isdigit()]
    df[base_cols] = df[base_cols].apply(pd.to_numeric, errors="coerce")
    df = add_financial_ratios(df)
    feature_cols = infer_feature_columns(df)
    df = df.sort_values([ID_COL, YEAR_COL]).reset_index(drop=True)

    if max_companies is not None:
        keep = df[ID_COL].drop_duplicates().head(max_companies)
        df = df[df[ID_COL].isin(keep)].reset_index(drop=True)

    return df


def balance_alive_companies(
    df: pd.DataFrame,
    alive_company_ratio: float | None,
    random_state: int,
) -> tuple[pd.DataFrame, dict[str, float | int | str] | None]:
    if alive_company_ratio is None or alive_company_ratio <= 0:
        return df, None

    company_status = df.groupby(ID_COL)["eventually_failed"].max()
    failed_companies = company_status[company_status == 1].index.to_numpy()
    alive_companies = company_status[company_status == 0].index.to_numpy()
    if len(failed_companies) == 0 or len(alive_companies) == 0:
        return df, {
            "alive_company_ratio": float(alive_company_ratio),
            "failed_companies_total": int(len(failed_companies)),
            "alive_companies_total": int(len(alive_companies)),
            "failed_companies_kept": int(len(failed_companies)),
            "alive_companies_kept": int(len(alive_companies)),
            "note": "No sampling applied because one class is empty.",
        }

    keep_alive_count = min(
        len(alive_companies),
        int(np.ceil(len(failed_companies) * alive_company_ratio)),
    )
    rng = np.random.default_rng(random_state)
    sampled_alive = rng.choice(alive_companies, size=keep_alive_count, replace=False)
    keep_companies = set(failed_companies.tolist()).union(sampled_alive.tolist())
    balanced = df[df[ID_COL].isin(keep_companies)].copy().reset_index(drop=True)
    summary = {
        "alive_company_ratio": float(alive_company_ratio),
        "failed_companies_total": int(len(failed_companies)),
        "alive_companies_total": int(len(alive_companies)),
        "failed_companies_kept": int(len(failed_companies)),
        "alive_companies_kept": int(keep_alive_count),
        "rows_before": int(len(df)),
        "rows_after": int(len(balanced)),
        "note": "Kept all failed companies and sampled alive companies before windowing.",
    }
    return balanced, summary


def infer_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in FEATURE_DESCRIPTIONS if c in df.columns]


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.mask(denominator.abs() < 1e-9)
    values = numerator / denominator
    return values.replace([np.inf, -np.inf], np.nan)


def add_financial_ratios(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["R1"] = safe_divide(df["X1"] - df["X14"], df["X10"])
    df["R2"] = safe_divide(df["X1"], df["X14"])
    df["R3"] = safe_divide(df["X17"], df["X10"])
    df["R4"] = safe_divide(df["X11"], df["X10"])
    df["R5"] = safe_divide(df["X6"], df["X10"])
    df["R6"] = safe_divide(df["X12"], df["X10"])
    df["R7"] = safe_divide(df["X4"], df["X10"])
    df["R8"] = safe_divide(df["X15"], df["X10"])
    df["R9"] = safe_divide(df["X9"], df["X10"])
    df["R10"] = safe_divide(df["X13"], df["X16"])
    df["R11"] = safe_divide(df["X18"], df["X16"])
    df["R12"] = safe_divide(df["X5"], df["X10"])
    df["R13"] = safe_divide(df["X7"], df["X9"])
    df["R14"] = safe_divide(df["X8"], df["X17"])
    df["R15"] = safe_divide(df["X6"], df["X16"])
    df["R16"] = safe_divide(df["X12"], df["X16"])
    df["R17"] = safe_divide(df["X16"], df["X10"])
    df["R18"] = safe_divide(df["X14"], df["X17"])
    df["R19"] = safe_divide(df["X2"], df["X16"])
    df["R20"] = safe_divide(df["X17"], df["X10"] - df["X17"])
    df["R21"] = safe_divide(df["X17"], df["X8"])
    df["R22"] = safe_divide(df["X1"] - df["X5"], df["X14"])
    df["R23"] = safe_divide(df["X6"], df["X10"] - df["X17"])
    df["R24"] = safe_divide(df["X2"], df["X5"])
    df["R25"] = safe_divide(df["X16"], df["X7"])
    return df


def write_preprocessing_diagnostics(df: pd.DataFrame, output_dir) -> None:
    """Write notebook-style EDA/preprocessing diagnostics without using labels for modeling."""
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_cols = infer_feature_columns(df)
    summary = pd.DataFrame(
        {
            "data_type": df.dtypes.astype(str),
            "missing_count": df.isna().sum(),
            "missing_pct": df.isna().mean() * 100.0,
            "unique_count": df.nunique(dropna=False),
        }
    )
    numeric = df.select_dtypes(include=[np.number])
    numeric_summary = numeric.agg(["min", "max"]).T
    summary = summary.join(numeric_summary, how="left")
    for i in range(min(3, len(df))):
        summary[f"example_{i + 1}"] = df.iloc[i].astype(str)
    summary.to_csv(output_dir / "dataset_summary.csv")

    df[LABEL_COL].value_counts(dropna=False).rename_axis("status_label").reset_index(
        name="rows"
    ).to_csv(output_dir / "raw_status_distribution.csv", index=False)
    df.groupby(ID_COL)[LABEL_COL].first().value_counts(dropna=False).rename_axis(
        "status_label"
    ).reset_index(name="companies").to_csv(
        output_dir / "company_status_distribution.csv",
        index=False,
    )
    if TARGET_COL in df.columns:
        df[TARGET_COL].value_counts(dropna=False).rename_axis(TARGET_COL).reset_index(
            name="rows"
        ).to_csv(output_dir / "event_target_distribution.csv", index=False)

    raw_cols = [c for c in df.columns if c.startswith("X") and c[1:].isdigit()]
    if raw_cols:
        q1 = df[raw_cols].quantile(0.25)
        q3 = df[raw_cols].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_mask = (df[raw_cols] < lower) | (df[raw_cols] > upper)
        pd.DataFrame(
            {
                "feature": raw_cols,
                "q1": q1.values,
                "q3": q3.values,
                "iqr": iqr.values,
                "lower_fence": lower.values,
                "upper_fence": upper.values,
                "outlier_count": outlier_mask.sum().values,
                "outlier_pct": (outlier_mask.mean() * 100.0).values,
            }
        ).to_csv(output_dir / "iqr_outlier_summary.csv", index=False)

    if feature_cols:
        corr = df[feature_cols].corr(numeric_only=True)
        corr.to_csv(output_dir / "feature_correlation_matrix.csv")
        pairs = []
        for i, left in enumerate(feature_cols):
            for right in feature_cols[i + 1 :]:
                value = corr.loc[left, right]
                if pd.notna(value) and abs(value) >= 0.95:
                    pairs.append(
                        {
                            "feature_1": left,
                            "feature_2": right,
                            "correlation": float(value),
                            "abs_correlation": float(abs(value)),
                        }
                    )
        pair_table = pd.DataFrame(
            pairs,
            columns=["feature_1", "feature_2", "correlation", "abs_correlation"],
        )
        if not pair_table.empty:
            pair_table = pair_table.sort_values("abs_correlation", ascending=False)
        pair_table.to_csv(output_dir / "high_correlation_pairs.csv", index=False)


def _scaled_scores(scores: np.ndarray) -> np.ndarray:
    scores = np.nan_to_num(scores.astype(float), nan=0.0, posinf=0.0, neginf=0.0)
    minimum = float(scores.min()) if len(scores) else 0.0
    maximum = float(scores.max()) if len(scores) else 0.0
    if maximum - minimum < 1e-12:
        return np.zeros_like(scores, dtype=float)
    return (scores - minimum) / (maximum - minimum)


def _benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    p_values = np.nan_to_num(p_values.astype(float), nan=1.0, posinf=1.0, neginf=1.0)
    p_values = np.clip(p_values, np.finfo(float).tiny, 1.0)
    order = np.argsort(p_values)
    ranked = p_values[order]
    n = len(ranked)
    adjusted = np.empty(n, dtype=float)
    running_min = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        running_min = min(running_min, ranked[i] * n / rank)
        adjusted[i] = running_min
    q_values = np.empty(n, dtype=float)
    q_values[order] = np.clip(adjusted, np.finfo(float).tiny, 1.0)
    return q_values


def univariate_feature_significance(
    x_train_current: np.ndarray,
    y_train: np.ndarray,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Train-only univariate feature tests for screening, not causal inference."""
    positive = x_train_current[y_train == 1]
    negative = x_train_current[y_train == 0]
    rows = []
    for i, feature in enumerate(feature_cols):
        pos_values = positive[:, i]
        neg_values = negative[:, i]
        pos_values = pos_values[np.isfinite(pos_values)]
        neg_values = neg_values[np.isfinite(neg_values)]
        if len(pos_values) == 0 or len(neg_values) == 0:
            mann_p = 1.0
            welch_p = 1.0
            effect = 0.0
            pos_mean = 0.0
            neg_mean = 0.0
            pos_median = 0.0
            neg_median = 0.0
        else:
            pos_mean = float(np.mean(pos_values))
            neg_mean = float(np.mean(neg_values))
            pos_median = float(np.median(pos_values))
            neg_median = float(np.median(neg_values))
            pooled = float(np.sqrt((np.var(pos_values) + np.var(neg_values)) / 2.0))
            effect = (pos_mean - neg_mean) / pooled if pooled > 1e-12 else 0.0
            try:
                from scipy.stats import mannwhitneyu, ttest_ind

                mann_p = float(
                    mannwhitneyu(pos_values, neg_values, alternative="two-sided").pvalue
                )
                welch_p = float(
                    ttest_ind(pos_values, neg_values, equal_var=False, nan_policy="omit").pvalue
                )
            except Exception:
                from sklearn.feature_selection import f_classif

                _, fallback_p = f_classif(x_train_current[:, [i]], y_train)
                mann_p = float(fallback_p[0])
                welch_p = float(fallback_p[0])
        rows.append(
            {
                "feature": feature,
                "bankrupt_mean": pos_mean,
                "nonbankrupt_mean": neg_mean,
                "bankrupt_median": pos_median,
                "nonbankrupt_median": neg_median,
                "standardized_mean_difference": effect,
                "abs_standardized_mean_difference": abs(effect),
                "mannwhitney_p_value": mann_p,
                "welch_p_value": welch_p,
            }
        )
    table = pd.DataFrame(rows)
    table["mannwhitney_q_value"] = _benjamini_hochberg(
        table["mannwhitney_p_value"].to_numpy(dtype=float)
    )
    significance = -np.log10(
        np.clip(table["mannwhitney_q_value"].to_numpy(dtype=float), np.finfo(float).tiny, 1.0)
    )
    effect = table["abs_standardized_mean_difference"].to_numpy(dtype=float)
    table["p_value_selection_score"] = _scaled_scores(significance) * _scaled_scores(effect)
    return table


def select_top_features(
    x_train_current: np.ndarray,
    y_train: np.ndarray,
    feature_cols: list[str],
    top_features: int,
    method: str = "ensemble",
    correlation_threshold: float | None = 0.98,
) -> tuple[np.ndarray, pd.DataFrame]:
    if top_features <= 0 or top_features >= len(feature_cols):
        selected = np.arange(len(feature_cols))
        scores = np.ones(len(feature_cols), dtype=float)
        significance_table = univariate_feature_significance(
            x_train_current,
            y_train,
            feature_cols,
        )
        score_table = pd.DataFrame(
            {
                "feature": feature_cols,
                "selection_score": scores,
                "selected": [i in set(selected.tolist()) for i in range(len(feature_cols))],
            }
        ).merge(significance_table, on="feature", how="left")
        return selected, score_table

    significance_table = univariate_feature_significance(
        x_train_current,
        y_train,
        feature_cols,
    )
    pvalue_scores = significance_table["p_value_selection_score"].to_numpy(dtype=float)

    if method == "mutual_info":
        try:
            from sklearn.feature_selection import mutual_info_classif

            scores = mutual_info_classif(
                x_train_current,
                y_train,
                discrete_features=False,
                random_state=439,
            )
        except Exception:
            from sklearn.feature_selection import f_classif

            scores, _ = f_classif(x_train_current, y_train)
        mi_scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        combined_scores = mi_scores
        logistic_scores = np.zeros_like(combined_scores)
        rf_scores = np.zeros_like(combined_scores)
    elif method == "p_value":
        combined_scores = pvalue_scores
        mi_scores = np.zeros_like(combined_scores)
        logistic_scores = np.zeros_like(combined_scores)
        rf_scores = np.zeros_like(combined_scores)
    elif method == "ensemble":
        try:
            from sklearn.feature_selection import mutual_info_classif

            mi_scores = mutual_info_classif(
                x_train_current,
                y_train,
                discrete_features=False,
                random_state=439,
            )
        except Exception:
            from sklearn.feature_selection import f_classif

            mi_scores, _ = f_classif(x_train_current, y_train)
        mi_scores = np.nan_to_num(mi_scores, nan=0.0, posinf=0.0, neginf=0.0)

        logistic = LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear")
        logistic.fit(x_train_current, y_train)
        logistic_scores = np.abs(logistic.coef_[0])

        forest = RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=20,
            class_weight="balanced",
            n_jobs=1,
            random_state=439,
        )
        forest.fit(x_train_current, y_train)
        rf_scores = forest.feature_importances_

        combined_scores = (
            _scaled_scores(mi_scores)
            + _scaled_scores(logistic_scores)
            + _scaled_scores(rf_scores)
        ) / 3.0
    else:
        raise ValueError("feature selection method must be 'ensemble', 'mutual_info', or 'p_value'.")

    ranked = np.argsort(combined_scores)[::-1]
    selected_ordered: list[int] = []
    if correlation_threshold is not None and 0 < correlation_threshold < 1:
        corr = np.corrcoef(x_train_current, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        for candidate in ranked:
            if all(abs(corr[candidate, kept]) < correlation_threshold for kept in selected_ordered):
                selected_ordered.append(int(candidate))
            if len(selected_ordered) >= top_features:
                break
    if len(selected_ordered) < top_features:
        for candidate in ranked:
            if int(candidate) not in selected_ordered:
                selected_ordered.append(int(candidate))
            if len(selected_ordered) >= top_features:
                break
    selected = np.asarray(selected_ordered, dtype=int)
    selected = np.sort(selected)

    score_table = pd.DataFrame(
        {
            "feature": feature_cols,
            "selection_score": combined_scores,
            "mutual_info_score": mi_scores,
            "logistic_abs_coef": logistic_scores,
            "random_forest_importance": rf_scores,
            "selected": [i in set(selected.tolist()) for i in range(len(feature_cols))],
        }
    ).merge(significance_table, on="feature", how="left").sort_values("selection_score", ascending=False)
    return selected, score_table


def apply_feature_selection(prepared: PreparedData, selected: np.ndarray) -> PreparedData:
    prepared.feature_cols = [prepared.feature_cols[i] for i in selected]
    prepared.x_train_seq = prepared.x_train_seq[:, :, selected]
    prepared.x_val_seq = prepared.x_val_seq[:, :, selected]
    prepared.x_test_seq = prepared.x_test_seq[:, :, selected]
    prepared.x_train_current = prepared.x_train_current[:, selected]
    prepared.x_val_current = prepared.x_val_current[:, selected]
    prepared.x_test_current = prepared.x_test_current[:, selected]
    prepared.clip_lower = prepared.clip_lower[selected]
    prepared.clip_upper = prepared.clip_upper[selected]
    return prepared


def undersample_training_windows(
    prepared: PreparedData,
    negative_ratio: float | None,
    random_state: int,
) -> PreparedData:
    if negative_ratio is None or negative_ratio <= 0:
        return prepared
    positives = np.flatnonzero(prepared.y_train == 1)
    negatives = np.flatnonzero(prepared.y_train == 0)
    if len(positives) == 0 or len(negatives) == 0:
        return prepared
    keep_negatives = min(len(negatives), int(np.ceil(len(positives) * negative_ratio)))
    rng = np.random.default_rng(random_state)
    sampled_negatives = rng.choice(negatives, size=keep_negatives, replace=False)
    keep = np.sort(np.concatenate([positives, sampled_negatives]))

    prepared.x_train_seq = prepared.x_train_seq[keep]
    prepared.x_train_current = prepared.x_train_current[keep]
    prepared.y_train = prepared.y_train[keep]
    prepared.train_meta = prepared.train_meta.iloc[keep].reset_index(drop=True)
    return prepared


def cap_training_negatives_per_company(
    prepared: PreparedData,
    max_negative_windows_per_company: int | None,
) -> PreparedData:
    """Keep all bankrupt windows, but limit repeated non-bankrupt windows per company.

    This is a leakage-safe analogue of notebook-style alive-row deduplication because it
    uses only training-window labels and years, not a company's eventual failure status.
    """
    if max_negative_windows_per_company is None or max_negative_windows_per_company <= 0:
        return prepared

    positive_idx = np.flatnonzero(prepared.y_train == 1)
    negative_idx = np.flatnonzero(prepared.y_train == 0)
    if len(positive_idx) == 0 or len(negative_idx) == 0:
        return prepared

    negative_meta = prepared.train_meta.iloc[negative_idx].copy()
    negative_meta["_original_idx"] = negative_idx
    selected_negative_idx = (
        negative_meta.sort_values([ID_COL, YEAR_COL])
        .groupby(ID_COL, sort=False)
        .tail(max_negative_windows_per_company)["_original_idx"]
        .to_numpy(dtype=int)
    )
    keep = np.sort(np.concatenate([positive_idx, selected_negative_idx]))

    prepared.x_train_seq = prepared.x_train_seq[keep]
    prepared.x_train_current = prepared.x_train_current[keep]
    prepared.y_train = prepared.y_train[keep]
    prepared.train_meta = prepared.train_meta.iloc[keep].reset_index(drop=True)
    return prepared


def training_window_summary(prepared: PreparedData, stage: str) -> dict[str, float | int | str]:
    company_counts = prepared.train_meta.groupby(ID_COL).size()
    negatives = prepared.train_meta.loc[prepared.y_train == 0, ID_COL]
    negative_company_count = int(negatives.nunique()) if len(negatives) else 0
    return {
        "stage": stage,
        "rows": int(len(prepared.y_train)),
        "bankrupt_rows": int((prepared.y_train == 1).sum()),
        "nonbankrupt_rows": int((prepared.y_train == 0).sum()),
        "bankrupt_rate": float(prepared.y_train.mean()) if len(prepared.y_train) else 0.0,
        "companies": int(prepared.train_meta[ID_COL].nunique()),
        "negative_companies": negative_company_count,
        "mean_windows_per_company": float(company_counts.mean()) if len(company_counts) else 0.0,
        "max_windows_per_company": int(company_counts.max()) if len(company_counts) else 0,
    }


def feature_profile_by_class(
    x_current: np.ndarray,
    y: np.ndarray,
    feature_cols: list[str],
) -> pd.DataFrame:
    rows = []
    for i, feature in enumerate(feature_cols):
        alive = x_current[y == 0, i]
        bankrupt = x_current[y == 1, i]
        alive_mean = float(np.mean(alive)) if len(alive) else np.nan
        bankrupt_mean = float(np.mean(bankrupt)) if len(bankrupt) else np.nan
        alive_median = float(np.median(alive)) if len(alive) else np.nan
        bankrupt_median = float(np.median(bankrupt)) if len(bankrupt) else np.nan
        pooled_std = float(np.std(x_current[:, i])) or 1.0
        rows.append(
            {
                "feature": feature,
                "alive_mean_scaled": alive_mean,
                "bankrupt_mean_scaled": bankrupt_mean,
                "mean_difference_scaled": bankrupt_mean - alive_mean,
                "absolute_mean_difference_scaled": abs(bankrupt_mean - alive_mean),
                "alive_median_scaled": alive_median,
                "bankrupt_median_scaled": bankrupt_median,
                "standardized_difference": (bankrupt_mean - alive_mean) / pooled_std,
            }
        )
    return pd.DataFrame(rows).sort_values("absolute_mean_difference_scaled", ascending=False)


def company_split(
    df: pd.DataFrame,
    test_size: float,
    validation_size: float,
    random_state: int,
) -> tuple[set[str], set[str], set[str]]:
    company_labels = df.groupby(ID_COL)[TARGET_COL].max().reset_index()
    train_val, test = train_test_split(
        company_labels,
        test_size=test_size,
        stratify=company_labels[TARGET_COL],
        random_state=random_state,
    )
    relative_val = validation_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=relative_val,
        stratify=train_val[TARGET_COL],
        random_state=random_state,
    )
    return set(train[ID_COL]), set(val[ID_COL]), set(test[ID_COL])


def make_windows(
    df: pd.DataFrame,
    feature_cols: list[str],
    window_size: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    sequences: list[np.ndarray] = []
    labels: list[int] = []
    meta_rows: list[dict[str, object]] = []
    current_rows: list[pd.Series] = []

    for company, group in df.groupby(ID_COL, sort=False):
        group = group.sort_values(YEAR_COL).reset_index(drop=True)
        if len(group) < window_size:
            continue
        features = group[feature_cols].to_numpy(dtype=float)
        targets = group[TARGET_COL].to_numpy(dtype=int)
        years = group[YEAR_COL].to_numpy(dtype=int)
        for end in range(window_size - 1, len(group)):
            start = end - window_size + 1
            sequences.append(features[start : end + 1])
            labels.append(int(targets[end]))
            meta_rows.append({ID_COL: company, YEAR_COL: int(years[end])})
            current_rows.append(group.loc[end, feature_cols])

    if not sequences:
        raise ValueError("No company has enough yearly observations to build sequence windows.")

    return (
        np.stack(sequences),
        np.asarray(labels, dtype=int),
        pd.DataFrame(meta_rows),
        pd.DataFrame(current_rows).reset_index(drop=True),
    )


def split_windows_by_year(
    df: pd.DataFrame,
    feature_cols: list[str],
    window_size: int,
    train_end_year: int,
    validation_end_year: int,
) -> dict[str, tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]]:
    x_all, y_all, meta_all, current_all = make_windows(df, feature_cols, window_size)
    years = meta_all[YEAR_COL].to_numpy(dtype=int)
    masks = {
        "train": years <= train_end_year,
        "val": (years > train_end_year) & (years <= validation_end_year),
        "test": years > validation_end_year,
    }
    splits = {}
    for name, mask in masks.items():
        if not mask.any():
            raise ValueError(f"Temporal split produced no {name} windows.")
        splits[name] = (
            x_all[mask],
            y_all[mask],
            meta_all.loc[mask].reset_index(drop=True),
            current_all.loc[mask].reset_index(drop=True),
        )
    return splits


def prepare_data(
    df: pd.DataFrame,
    window_size: int,
    test_size: float,
    validation_size: float,
    random_state: int,
    split_strategy: str = "temporal",
    train_end_year: int = 2011,
    validation_end_year: int = 2014,
) -> PreparedData:
    feature_cols = infer_feature_columns(df)
    if split_strategy == "temporal":
        split_dfs = {
            "train": df[df[YEAR_COL] <= train_end_year].copy(),
            "val": df[(df[YEAR_COL] > train_end_year) & (df[YEAR_COL] <= validation_end_year)].copy(),
            "test": df[df[YEAR_COL] > validation_end_year].copy(),
        }
        splits = split_windows_by_year(
            df,
            feature_cols,
            window_size,
            train_end_year=train_end_year,
            validation_end_year=validation_end_year,
        )
    elif split_strategy == "company":
        train_companies, val_companies, test_companies = company_split(
            df, test_size=test_size, validation_size=validation_size, random_state=random_state
        )
        split_dfs = {
            "train": df[df[ID_COL].isin(train_companies)].copy(),
            "val": df[df[ID_COL].isin(val_companies)].copy(),
            "test": df[df[ID_COL].isin(test_companies)].copy(),
        }
        splits = {
            name: make_windows(split_df, feature_cols, window_size)
            for name, split_df in split_dfs.items()
        }
    else:
        raise ValueError("split_strategy must be either 'temporal' or 'company'.")

    x_train, y_train, train_meta, train_current_raw = splits["train"]
    x_val, y_val, val_meta, val_current_raw = splits["val"]
    x_test, y_test, test_meta, test_current_raw = splits["test"]

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_flat = x_train.reshape(-1, len(feature_cols))
    imputer.fit(train_flat)
    train_imputed = imputer.transform(train_flat)
    clip_lower = np.nanpercentile(train_imputed, 1, axis=0)
    clip_upper = np.nanpercentile(train_imputed, 99, axis=0)
    train_clipped = np.clip(train_imputed, clip_lower, clip_upper)
    scaler.fit(train_clipped)

    def transform_seq(x: np.ndarray) -> np.ndarray:
        flat = x.reshape(-1, len(feature_cols))
        imputed = imputer.transform(flat)
        clipped = np.clip(imputed, clip_lower, clip_upper)
        transformed = scaler.transform(clipped)
        return transformed.reshape(x.shape)

    def transform_current(current: pd.DataFrame) -> np.ndarray:
        imputed = imputer.transform(current[feature_cols].to_numpy(dtype=float))
        clipped = np.clip(imputed, clip_lower, clip_upper)
        return scaler.transform(clipped)

    return PreparedData(
        feature_cols=feature_cols,
        x_train_seq=transform_seq(x_train),
        x_val_seq=transform_seq(x_val),
        x_test_seq=transform_seq(x_test),
        x_train_current=transform_current(train_current_raw),
        x_val_current=transform_current(val_current_raw),
        x_test_current=transform_current(test_current_raw),
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        train_meta=train_meta,
        val_meta=val_meta,
        test_meta=test_meta,
        train_df=split_dfs["train"],
        val_df=split_dfs["val"],
        test_df=split_dfs["test"],
        scaler=scaler,
        imputer=imputer,
        clip_lower=clip_lower,
        clip_upper=clip_upper,
        raw_val_current=val_current_raw,
        raw_test_current=test_current_raw,
    )


def altman_proxy_score(raw_current: pd.DataFrame) -> np.ndarray:
    """Approximate public-firm Altman Z-score from available Compustat-like columns."""
    eps = 1e-9
    total_assets = raw_current["X10"].to_numpy(dtype=float) + eps
    total_liabilities = raw_current["X17"].to_numpy(dtype=float) + eps
    working_capital = raw_current["X1"].to_numpy(dtype=float) - raw_current["X14"].to_numpy(dtype=float)
    retained_earnings = raw_current["X15"].to_numpy(dtype=float)
    ebit = raw_current["X12"].to_numpy(dtype=float)
    market_value_equity = raw_current["X8"].to_numpy(dtype=float)
    sales = raw_current["X9"].to_numpy(dtype=float)
    return (
        1.2 * (working_capital / total_assets)
        + 1.4 * (retained_earnings / total_assets)
        + 3.3 * (ebit / total_assets)
        + 0.6 * (market_value_equity / total_liabilities)
        + 1.0 * (sales / total_assets)
    )


def temporal_summary_features(x_seq: np.ndarray) -> np.ndarray:
    """Create compact trajectory features from each rolling time window."""
    current = x_seq[:, -1, :]
    previous = x_seq[:, -2, :] if x_seq.shape[1] >= 2 else x_seq[:, -1, :]
    first = x_seq[:, 0, :]
    mean = x_seq.mean(axis=1)
    std = x_seq.std(axis=1)
    one_year_delta = current - previous
    window_delta = current - first
    return np.concatenate([current, one_year_delta, window_delta, mean, std], axis=1)


def temporal_summary_feature_names(feature_cols: list[str]) -> list[str]:
    prefixes = ["current", "one_year_delta", "window_delta", "window_mean", "window_std"]
    return [f"{prefix}_{feature}" for prefix in prefixes for feature in feature_cols]
