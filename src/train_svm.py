"""Train and evaluate TF-IDF + Linear SVM on the shared dataset split.

Supports either:
1. Loading the shared Hugging Face dataset (`WillisBack/dataset-financial-user-claim`)
   and reproducing the exact cleaning and stratified 80/20 split (`SEED=42`) from
   the group's preparation notebook, plus an internal validation split for tuning `C`.
2. Loading pre-split CSV/Parquet files via `--train-path`, `--val-path`, `--test-path`.

Evaluates both Logistic Regression (baseline) and Linear SVM on the exact same
test set, saves confusion matrices, classification reports, top confusion pairs,
error-analysis samples, and trained pipelines for Hugging Face upload.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SEED = 42
DEFAULT_HF_DATASET = "WillisBack/dataset-financial-user-claim"


def load_split(path: Path, text_col: str, label_col: str) -> tuple[pd.Series, pd.Series]:
    """Load a CSV or Parquet split and return cleaned text and label series."""
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")

    df = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    missing = {text_col, label_col} - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns {sorted(missing)} in {path}")

    subset = df[[text_col, label_col]].dropna()
    texts = subset[text_col].astype(str).str.strip()
    labels = subset[label_col]
    valid_mask = texts != ""
    return texts[valid_mask], labels[valid_mask]


def load_shared_hf_splits(
    dataset_name: str,
    val_fraction: float = 0.10,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, pd.Series, list[str]]:
    """Reproduce the exact shared cleaning + stratified 80/20 split from the notebook.

    Also creates a stratified validation subset from the training split for tuning `C`
    without touching the shared 20% test set.
    """
    from datasets import load_dataset

    dataset = load_dataset(dataset_name)
    train_raw = dataset["train"].to_pandas()
    test_raw = dataset["test"].to_pandas()
    categories = list(dataset["train"].features["label"].names)

    combined_df = pd.concat([train_raw, test_raw], ignore_index=True)
    label_counts = combined_df.groupby("text")["label"].nunique()
    ambiguous_texts = label_counts[label_counts > 1].index

    clean_df = combined_df[~combined_df["text"].isin(ambiguous_texts)].copy()
    clean_df = clean_df.drop_duplicates(subset="text")

    x_train_full, x_test, y_train_full, y_test = train_test_split(
        clean_df["text"],
        clean_df["label"],
        test_size=0.20,
        random_state=SEED,
        stratify=clean_df["label"],
    )

    x_train_tune, x_val, y_train_tune, y_val = train_test_split(
        x_train_full,
        y_train_full,
        test_size=val_fraction,
        random_state=SEED,
        stratify=y_train_full,
    )
    return x_train_full, y_train_full, x_train_tune, y_train_tune, x_val, y_val, x_test, y_test, categories


def build_svm_pipeline(
    c_value: float = 1.0,
    max_features: int = 50000,
    ngram_max: int = 2,
    sublinear_tf: bool = False,
) -> Pipeline:
    """Create a TF-IDF + LinearSVC classification pipeline matching shared TF-IDF features."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, ngram_max),
                    max_features=max_features,
                    sublinear_tf=sublinear_tf,
                ),
            ),
            (
                "classifier",
                LinearSVC(
                    C=c_value,
                    class_weight="balanced",
                    random_state=SEED,
                ),
            ),
        ]
    )


def build_baseline_lr_pipeline(max_features: int = 50000, ngram_max: int = 2) -> Pipeline:
    """Create the TF-IDF + Logistic Regression baseline pipeline from the notebook."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, ngram_max),
                    max_features=max_features,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=SEED,
                ),
            ),
        ]
    )


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray, model_name: str) -> dict[str, Any]:
    """Compute standard multi-class classification metrics."""
    return {
        "model": model_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def map_label_name(value: Any, categories: list[str] | None) -> str:
    """Convert an integer class ID or label value into a human-readable category name."""
    if categories is not None:
        try:
            idx = int(value)
            if 0 <= idx < len(categories):
                return categories[idx]
        except (TypeError, ValueError):
            pass
    return str(value)


def save_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    labels: list[Any],
    display_names: list[str],
    output_path: Path,
    title: str,
) -> None:
    """Plot and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig_size = max(9, len(display_names) * 0.95)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=display_names,
        yticklabels=display_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("Actual Category")
    ax.set_title(title)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def export_error_analysis(
    x_test: pd.Series,
    y_test: pd.Series,
    y_pred: np.ndarray,
    pipeline: Pipeline,
    output_path: Path,
    categories: list[str] | None = None,
    top_confusions_path: Path | None = None,
    max_rows: int = 200,
) -> int:
    """Export misclassified test examples and top confusion pairs for review."""
    y_true_arr = y_test.to_numpy()
    mismatch_mask = y_true_arr != y_pred
    misclassified_idx = np.flatnonzero(mismatch_mask)

    if len(misclassified_idx) == 0:
        pd.DataFrame(columns=["text", "true_label", "predicted_label", "decision_margin"]).to_csv(
            output_path, index=False
        )
        return 0

    true_names = [map_label_name(v, categories) for v in y_true_arr[misclassified_idx]]
    pred_names = [map_label_name(v, categories) for v in y_pred[misclassified_idx]]

    if top_confusions_path is not None:
        pairs_df = (
            pd.DataFrame({"actual": true_names, "predicted": pred_names})
            .groupby(["actual", "predicted"])
            .size()
            .sort_values(ascending=False)
            .reset_index(name="count")
        )
        pairs_df.head(20).to_csv(top_confusions_path, index=False)

    scores = pipeline.decision_function(x_test.iloc[misclassified_idx])
    if scores.ndim == 1:
        margins = np.abs(scores)
    else:
        sorted_scores = np.sort(scores, axis=1)
        margins = sorted_scores[:, -1] - sorted_scores[:, -2]

    errors_df = pd.DataFrame(
        {
            "text": x_test.iloc[misclassified_idx].to_numpy(),
            "true_label": true_names,
            "predicted_label": pred_names,
            "decision_margin": margins,
        }
    ).sort_values("decision_margin", ascending=False)

    errors_df.head(max_rows).to_csv(output_path, index=False)
    return int(len(misclassified_idx))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TF-IDF + Linear SVM and compare with Logistic Regression.")
    parser.add_argument("--hf-dataset", type=str, default=DEFAULT_HF_DATASET)
    parser.add_argument("--train-path", type=Path, default=None)
    parser.add_argument("--val-path", type=Path, default=None)
    parser.add_argument("--test-path", type=Path, default=None)
    parser.add_argument("--text-col", type=str, default="text")
    parser.add_argument("--label-col", type=str, default="label")
    parser.add_argument("--baseline-model", type=Path, default=None, help="Optional pre-trained baseline .joblib pipeline.")
    parser.add_argument("--train-baseline", action="store_true", help="Train Logistic Regression baseline on the same split if no .joblib is provided.")
    parser.add_argument("--model-out", type=Path, default=Path("models/linear_svm_pipeline.joblib"))
    parser.add_argument("--labels-out", type=Path, default=Path("models/labels.json"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--max-features", type=int, default=50000)
    parser.add_argument("--ngram-max", type=int, default=2)
    parser.add_argument(
        "--c-grid",
        type=float,
        nargs="+",
        default=[0.25, 0.5, 1.0, 2.0],
        help="Regularization values evaluated on the validation set.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.outputs_dir.mkdir(parents=True, exist_ok=True)

    categories: list[str] | None = None
    if args.train_path and args.val_path and args.test_path:
        x_train_full, y_train_full = load_split(args.train_path, args.text_col, args.label_col)
        x_val, y_val = load_split(args.val_path, args.text_col, args.label_col)
        x_test, y_test = load_split(args.test_path, args.text_col, args.label_col)
        x_train_tune, y_train_tune = x_train_full, y_train_full
    else:
        (
            x_train_full,
            y_train_full,
            x_train_tune,
            y_train_tune,
            x_val,
            y_val,
            x_test,
            y_test,
            categories,
        ) = load_shared_hf_splits(args.hf_dataset)

    print(
        f"Loaded shared dataset -> train_full: {len(x_train_full):,}, "
        f"val (for C tuning): {len(x_val):,}, test: {len(x_test):,}"
    )

    if categories is not None:
        args.labels_out.write_text(json.dumps(categories, indent=2), encoding="utf-8")
        print(f"Saved {len(categories)} category names to {args.labels_out}")

    best_c = args.c_grid[0]
    best_val_f1 = -1.0
    for c_value in args.c_grid:
        candidate = build_svm_pipeline(c_value, args.max_features, args.ngram_max)
        candidate.fit(x_train_tune, y_train_tune)
        val_pred = candidate.predict(x_val)
        val_f1 = float(f1_score(y_val, val_pred, average="macro", zero_division=0))
        print(f"Validation macro F1 (C={c_value}): {val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_c = c_value

    print(f"\nRefitting best Linear SVM (C={best_c}, val macro F1={best_val_f1:.4f}) on full training split...")
    best_pipeline = build_svm_pipeline(best_c, args.max_features, args.ngram_max)
    best_pipeline.fit(x_train_full, y_train_full)

    svm_test_pred = best_pipeline.predict(x_test)
    results = [compute_metrics(y_test, svm_test_pred, f"TF-IDF + Linear SVM (C={best_c})")]

    raw_labels = sorted(y_test.unique().tolist())
    display_names = [map_label_name(lbl, categories) for lbl in raw_labels]

    svm_report = classification_report(y_test, svm_test_pred, target_names=display_names, zero_division=0)
    print("\n=== Linear SVM Test Classification Report ===")
    print(svm_report)
    (args.outputs_dir / "svm_classification_report.txt").write_text(svm_report, encoding="utf-8")

    save_confusion_matrix(
        y_test,
        svm_test_pred,
        labels=raw_labels,
        display_names=display_names,
        output_path=args.outputs_dir / "svm_confusion_matrix.png",
        title="TF-IDF + Linear SVM Confusion Matrix (Test Set)",
    )

    total_errors = export_error_analysis(
        x_test=x_test,
        y_test=y_test,
        y_pred=svm_test_pred,
        pipeline=best_pipeline,
        output_path=args.outputs_dir / "error_analysis.csv",
        categories=categories,
        top_confusions_path=args.outputs_dir / "top_confusions.csv",
    )
    print(f"Exported error analysis ({total_errors:,} total misclassifications) to {args.outputs_dir}")

    baseline_pipeline = None
    if args.baseline_model is not None and args.baseline_model.exists():
        baseline_pipeline = joblib.load(args.baseline_model)
    elif args.train_baseline:
        print("\nTraining TF-IDF + Logistic Regression baseline on the identical training split...")
        baseline_pipeline = build_baseline_lr_pipeline(args.max_features, args.ngram_max)
        baseline_pipeline.fit(x_train_full, y_train_full)
        joblib.dump(baseline_pipeline, args.model_out.parent / "logistic_regression_baseline.joblib")

    if baseline_pipeline is not None:
        baseline_pred = baseline_pipeline.predict(x_test)
        results.insert(0, compute_metrics(y_test, baseline_pred, "TF-IDF + Logistic Regression (Baseline)"))

        baseline_report = classification_report(
            y_test, baseline_pred, target_names=display_names, zero_division=0
        )
        (args.outputs_dir / "baseline_classification_report.txt").write_text(baseline_report, encoding="utf-8")
        save_confusion_matrix(
            y_test,
            baseline_pred,
            labels=raw_labels,
            display_names=display_names,
            output_path=args.outputs_dir / "baseline_confusion_matrix.png",
            title="TF-IDF + Logistic Regression Confusion Matrix (Test Set)",
        )

    comparison_df = pd.DataFrame(results)
    comparison_df.to_csv(args.outputs_dir / "model_comparison.csv", index=False)
    print("\n=== Test Set Model Comparison ===")
    print(comparison_df.to_string(index=False))

    joblib.dump(best_pipeline, args.model_out)
    print(f"\nSaved trained Linear SVM pipeline to {args.model_out}")


def load_split_test_from_hf(dataset_name: str) -> tuple[pd.Series, pd.Series]:
    """Return the exact shared 20% test split matching Jenipher's notebook."""
    from datasets import load_dataset

    dataset = load_dataset(dataset_name)
    combined_df = pd.concat(
        [dataset["train"].to_pandas(), dataset["test"].to_pandas()],
        ignore_index=True,
    )
    label_counts = combined_df.groupby("text")["label"].nunique()
    ambiguous_texts = label_counts[label_counts > 1].index
    clean_df = combined_df[~combined_df["text"].isin(ambiguous_texts)].drop_duplicates(subset="text")

    _, x_test, _, y_test = train_test_split(
        clean_df["text"],
        clean_df["label"],
        test_size=0.20,
        random_state=SEED,
        stratify=clean_df["label"],
    )
    return x_test, y_test


if __name__ == "__main__":
    main()
