"""Upload the trained scikit-learn pipeline and label mapping to Hugging Face Hub.

Reads HF_TOKEN from environment variables so no credentials are ever stored in
code or git history.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload trained model artifact to Hugging Face Hub.")
    parser.add_argument("--repo-id", type=str, required=True, help="Target HF repo, e.g. username/financial-complaint-svm")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/linear_svm_pipeline.joblib"),
        help="Local path to the saved .joblib model pipeline.",
    )
    parser.add_argument(
        "--labels-path",
        type=Path,
        default=Path("models/labels.json"),
        help="Optional path to labels.json mapping class IDs to category names.",
    )
    parser.add_argument(
        "--path-in-repo",
        type=str,
        default="linear_svm_pipeline.joblib",
        help="Destination filename inside the Hugging Face repository.",
    )
    parser.add_argument("--private", action="store_true", help="Create the Hugging Face model repo as private.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    token = os.getenv("HF_TOKEN")
    if not token:
        raise EnvironmentError(
            "HF_TOKEN environment variable is not set. "
            "Export a Hugging Face write token in your terminal before running this script."
        )

    if not args.model_path.exists():
        raise FileNotFoundError(f"Model file not found: {args.model_path}")

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(args.model_path),
        path_in_repo=args.path_in_repo,
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Upload trained TF-IDF + Linear SVM pipeline",
    )
    print(f"Uploaded {args.model_path} to https://huggingface.co/{args.repo_id}")

    if args.labels_path.exists():
        api.upload_file(
            path_or_fileobj=str(args.labels_path),
            path_in_repo="labels.json",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="Upload category label mapping (labels.json)",
        )
        print(f"Uploaded {args.labels_path} to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
