"""Train and evaluate a TF-IDF + Linear SVM model on the shared dataset split.

Also supports side-by-side comparison against the saved Logistic Regression
baseline on the exact same test set, confusion matrix plotting, and exporting
misclassified examples for error analysis.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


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
    labels = subset[label_col].astype(str).str.strip()
    valid_mask = (texts != "") & (labels != "")
    return texts[valid_mask], labels[valid_mask]


def build_svm_pipeline(c_value: float, max_features: int, ngram_max: int) -> Pipeline:
    """Create a TF-IDF + LinearSVC classification pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, ngram_max),
                    max_features=max_features,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LinearSVC(
                    C=c_value,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray, model_name: str) -> dict[str, Any]:
    """Compute standard multi-class classification metrics."""
    return {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def save_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    labels: list[str],
    output_path: Path,
    title: str,
) -> None:
    """Plot and save a normalized confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig_size = max(8, len(labels) * 0.85)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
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
    max_rows: int = 200,
) -> int:
    """Export misclassified test examples sorted by decision confidence for review."""
    mismatch_mask = y_test.to_numpy() != y_pred
    misclassified_idx = np.flatnonzero(mismatch_mask)
    if len(misclassified_idx) == 0:
        pd.DataFrame(columns=["text", "true_label", "predicted_label", "decision_margin"]).to_csv(
            output_path, index=False
        )
        return 0

    scores = pipeline.decision_function(x_test.iloc[misclassified_idx])
    if scores.ndim == 1:
        margins = np.abs(scores)
    else:
        sorted_scores = np.sort(scores, axis=1)
        margins = sorted_scores[:, -1] - sorted_scores[:, -2]

    errors_df = pd.DataFrame(
        {
            "text": x_test.iloc[misclassified_idx].to_numpy(),
            "true_label": y_test.iloc[misclassified_idx].to_numpy(),
            "predicted_label": y_pred[misclassified_idx],
            "decision_margin": margins,
        }
    ).sort_values("decision_margin", ascending=False)

    errors_df.head(max_rows).to_csv(output_path, index=False)
    return int(len(misclassified_idx))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TF-IDF + Linear SVM and compare with baseline.")
    parser.add_argument("--train-path", type=Path, default=Path("data/processed/train.csv"))
    parser.add_argument("--val-path", type=Path, default=Path("data/processed/val.csv"))
    parser.add_argument("--test-path", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument("--text-col", type=str, default="narrative")
    parser.add_argument("--label-col", type=str, default="product")
    parser.add_argument("--baseline-model", type=Path, default=None, help="Optional path to baseline .joblib pipeline.")
    parser.add_argument("--model-out", type=Path, default=Path("models/linear_svm_pipeline.joblib"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--max-features", type=int, default=50000)
    parser.add_argument("--ngram-max", type=int, default=2)
    parser.add_argument(
        "--c-grid",
        type=float,
        nargs="+",
        default=[0.1, 0.5, 1.0, 2.0],
        help="Regularization values evaluated on the validation set.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.outputs_dir.mkdir(parents=True, exist_ok=True)

    x_train, y_train = load_split(args.train_path, args.text_col, args.label_col)
    x_val, y_val = load_split(args.val_path, args.text_col, args.label_col)
    x_test, y_test = load_split(args.test_path, args.text_col, args.label_col)

    print(f"Loaded splits -> train: {len(x_train)}, val: {len(x_val)}, test: {len(x_test)}")

    best_c = args.c_grid[0]
    best_val_f1 = -1.0
    best_pipeline: Pipeline | None = None

    for c_value in args.c_grid:
        candidate = build_svm_pipeline(c_value, args.max_features, args.ngram_max)
        candidate.fit(x_train, y_train)
        val_pred = candidate.predict(x_val)
        val_f1 = f1_score(y_val, val_pred, average="macro", zero_division=0)
        print(f"Validation macro F1 (C={c_value}): {val_f1:.4f}")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_c = c_value
            best_pipeline = candidate

    assert best_pipeline is not None
    print(f"\nSelected Linear SVM with C={best_c} (val macro F1={best_val_f1:.4f})")

    svm_test_pred = best_pipeline.predict(x_test)
    results = [compute_metrics(y_test, svm_test_pred, f"TF-IDF + Linear SVM (C={best_c})")]

    labels = sorted(y_test.unique().tolist())
    svm_report = classification_report(y_test, svm_test_pred, zero_division=0)
    print("\n=== Linear SVM Test Classification Report ===")
    print(svm_report)
    (args.outputs_dir / "svm_classification_report.txt").write_text(svm_report, encoding="utf-8")

    save_confusion_matrix(
        y_test,
        svm_test_pred,
        labels=labels,
        output_path=args.outputs_dir / "svm_confusion_matrix.png",
        title="TF-IDF + Linear SVM Confusion Matrix (Test Set)",
    )

    total_errors = export_error_analysis(
        x_test=x_test,
        y_test=y_test,
        y_pred=svm_test_pred,
        pipeline=best_pipeline,
        output_path=args.outputs_dir / "error_analysis.csv",
    )
    print(f"Exported error analysis samples ({total_errors} total misclassifications) to outputs/error_analysis.csv")

    if args.baseline_model is not None and args.baseline_model.exists():
        baseline_pipeline = joblib.load(args.baseline_model)
        baseline_pred = baseline_pipeline.predict(x_test)
        results.insert(0, compute_metrics(y_test, baseline_pred, "TF-IDF + Logistic Regression (Baseline)"))

        baseline_report = classification_report(y_test, baseline_pred, zero_division=0)
        (args.outputs_dir / "baseline_classification_report.txt").write_text(baseline_report, encoding="utf-8")
        save_confusion_matrix(
            y_test,
            baseline_pred,
            labels=labels,
            output_path=args.outputs_dir / "baseline_confusion_matrix.png",
            title="TF-IDF + Logistic Regression Confusion Matrix (Test Set)",
        )

    comparison_df = pd.DataFrame(results)
    comparison_df.to_csv(args.outputs_dir / "model_comparison.csv", index=False)
    print("\n=== Test Set Model Comparison ===")
    print(comparison_df.to_string(index=False))

    joblib.dump(best_pipeline, args.model_out)
    print(f"\nSaved trained Linear SVM pipeline to {args.model_out}")


if __name__ == "__main__":
    main()
