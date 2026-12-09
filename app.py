"""Streamlit application for Financial Complaint Classification Using NLP.

Loads the trained TF-IDF + Linear SVM pipeline from Hugging Face Hub,
validates user input, and presents predictions clearly for non-technical users
across both mobile and desktop viewports.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import re
from typing import Any

import joblib
import numpy as np
from PIL import Image, UnidentifiedImageError
import pytesseract
import streamlit as st
from huggingface_hub import hf_hub_download

MIN_CHARS = 15
MIN_WORDS = 4
MAX_CHARS = 15000

DEFAULT_CATEGORIES = [
    "Bank account",
    "Consumer Loan",
    "Credit card",
    "Credit reporting",
    "Debt collection",
    "Money transfer",
    "Mortgage",
    "Other financial service",
    "Payday loan",
    "Student loan",
    "Vehicle loan or lease",
]

SAMPLE_COMPLAINTS = {
    "Credit Reporting": (
        "I checked my credit report last week and noticed two late payment entries "
        "that do not belong to my account. I submitted a dispute with supporting "
        "bank statements, but the bureau has not corrected the error."
    ),
    "Debt Collection": (
        "A collection agency has been calling my workplace repeatedly about a medical "
        "bill I already paid in full last year. They refuse to send written debt "
        "validation even after I requested it twice."
    ),
    "Mortgage": (
        "My mortgage servicer failed to apply my extra principal payment properly and "
        "incorrectly charged an escrow shortage fee on my monthly statement."
    ),
}


def get_config_value(key: str, default: str = "") -> str:
    """Read configuration from Streamlit secrets or environment variables."""
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.getenv(key, default).strip()


@st.cache_resource(show_spinner="Loading classification model...")
def load_local_model_fallback() -> tuple[Any, list[str]]:
    """Load locally trained model for preview when HF_REPO_ID is not yet configured."""
    models_dir = Path(__file__).resolve().parent / "models"
    model_path = models_dir / "linear_svm_pipeline.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Local preview model not found at {model_path}")
    model = joblib.load(model_path)

    labels = list(DEFAULT_CATEGORIES)
    labels_path = models_dir / "labels.json"
    if labels_path.exists():
        loaded_labels = json.loads(labels_path.read_text(encoding="utf-8"))
        if isinstance(loaded_labels, list) and loaded_labels:
            labels = [str(item) for item in loaded_labels]
    return model, labels


@st.cache_resource(show_spinner="Loading classification model from Hugging Face Hub...")
def load_model_from_hf(repo_id: str, filename: str) -> tuple[Any, list[str]]:
    """Download and cache the trained scikit-learn pipeline and label mapping from HF Hub."""
    token = get_config_value("HF_TOKEN") or None
    local_path = hf_hub_download(repo_id=repo_id, filename=filename, token=token)
    model = joblib.load(local_path)

    labels = list(DEFAULT_CATEGORIES)
    try:
        labels_path = hf_hub_download(repo_id=repo_id, filename="labels.json", token=token)
        loaded_labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
        if isinstance(loaded_labels, list) and loaded_labels:
            labels = [str(item) for item in loaded_labels]
    except Exception:
        pass
    return model, labels


def validate_complaint_text(text: str) -> tuple[bool, str]:
    """Validate complaint narrative input and return (is_valid, error_message)."""
    cleaned = text.strip()
    if not cleaned:
        return False, "Please enter a financial complaint description before clicking Classify."

    if len(cleaned) < MIN_CHARS:
        return (
            False,
            f"Your input is too short ({len(cleaned)} characters). "
            f"Please provide at least {MIN_CHARS} characters describing the issue.",
        )

    if len(cleaned) > MAX_CHARS:
        return (
            False,
            f"Your input exceeds the {MAX_CHARS:,}-character limit. "
            "Please shorten the complaint narrative and try again.",
        )

    words = re.findall(r"[A-Za-z]+", cleaned)
    if len(words) < MIN_WORDS:
        return (
            False,
            f"Please describe the complaint using at least {MIN_WORDS} real words "
            "(numbers or symbols alone cannot be classified).",
        )

    unique_letters = {ch.lower() for ch in cleaned if ch.isalpha()}
    if len(unique_letters) < 4:
        return (
            False,
            "The text does not appear to contain a valid complaint description. "
            "Please write a clear sentence explaining what happened.",
        )

    return True, ""


def format_label(raw_label: Any, label_names: list[str] | None) -> str:
    """Map integer class IDs to readable category names when label_names is provided."""
    if label_names is not None:
        try:
            idx = int(raw_label)
            if 0 <= idx < len(label_names):
                return label_names[idx]
        except (TypeError, ValueError):
            pass
    return str(raw_label)


def compute_top_predictions(
    model: Any,
    text: str,
    top_k: int = 3,
    label_names: list[str] | None = None,
) -> list[tuple[str, float]]:
    """Return top-k (category, relative_score) pairs from the fitted classifier."""
    classes = getattr(model, "classes_", None)
    if classes is None:
        predicted = format_label(model.predict([text])[0], label_names)
        return [(predicted, 1.0)]

    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba([text])[0], dtype=float)
    elif hasattr(model, "decision_function"):
        raw_scores = np.asarray(model.decision_function([text]), dtype=float)
        if raw_scores.ndim == 1 or raw_scores.shape[1] == 1:
            score = float(raw_scores.ravel()[0])
            pos_prob = 1.0 / (1.0 + np.exp(-score))
            probs = np.array([1.0 - pos_prob, pos_prob], dtype=float)
        else:
            scores = raw_scores[0]
            shifted = scores - np.max(scores)
            exp_scores = np.exp(shifted)
            probs = exp_scores / np.sum(exp_scores)
    else:
        predicted = format_label(model.predict([text])[0], label_names)
        return [(predicted, 1.0)]

    top_indices = np.argsort(probs)[::-1][:top_k]
    return [(format_label(classes[idx], label_names), float(probs[idx])) for idx in top_indices]


def apply_custom_theme() -> None:
    """Apply Black & Butter Yellow styling with the custom background image."""
    bg_css = (
        "background: radial-gradient(circle at top left, #1B2028 0%, #0B0E11 60%, #07090B 100%);"
    )
    assets_dir = Path(__file__).resolve().parent / "assets"
    for filename in ("background.jpg", "background.png", "happy_client_bg.png", "happy_client_bg.jpg"):
        candidate = assets_dir / filename
        if candidate.exists():
            mime = "image/png" if candidate.suffix.lower() == ".png" else "image/jpeg"
            encoded = base64.b64encode(candidate.read_bytes()).decode("ascii")
            bg_css = (
                f'background: linear-gradient(rgba(11, 14, 17, 0.56), rgba(11, 14, 17, 0.68)), '
                f'url("data:{mime};base64,{encoded}") center / cover no-repeat fixed;'
            )
            break

    st.markdown(
        f"""
        <style>
        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}
        .stApp {{
            {bg_css}
        }}
        .block-container {{
            background-color: rgba(14, 18, 23, 0.62);
            border: 1px solid rgba(247, 224, 123, 0.42);
            border-radius: 18px;
            padding: 2rem 1.75rem;
            margin-top: 3rem;
            margin-bottom: 2rem;
            box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45);
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
        }}
        h1, h2, h3 {{
            color: #F7E07B !important;
        }}
        .stApp p, .stApp label, .stCaption, .stTextArea textarea {{
            color: #FFFFFF !important;
            -webkit-font-smoothing: antialiased;
        }}
        .stTextArea label p {{
            color: #F7E07B !important;
            font-weight: 600;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.5rem;
        }}
        .stTabs [data-baseweb="tab"] {{
            color: #FFFFFF !important;
        }}
        .stTabs [aria-selected="true"] {{
            color: #F7E07B !important;
            border-bottom-color: #F7E07B !important;
        }}
        .stButton > button[kind="primary"] {{
            background-color: #F7E07B;
            color: #0B0E11 !important;
            border: none;
            font-weight: 700;
        }}
        .stButton > button[kind="primary"] p {{
            color: #0B0E11 !important;
        }}
        .stButton > button[kind="primary"]:hover {{
            background-color: #FDE992;
            color: #0B0E11 !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def extract_text_from_image(image_bytes: bytes) -> tuple[bool, str]:
    """Extract printed complaint text from an uploaded PNG/JPG image via OCR."""
    if not image_bytes:
        return False, "The uploaded image file is empty. Please upload a valid PNG or JPG image."

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return False, "Could not read this image file. Please upload a valid PNG or JPG screenshot."

    try:
        extracted = pytesseract.image_to_string(image).strip()
    except pytesseract.TesseractNotFoundError:
        return (
            False,
            "OCR engine (Tesseract) is not installed on this local machine. "
            "It runs automatically on the live hosted app, or you can type the complaint in the Text tab.",
        )
    except Exception as exc:
        return False, f"Could not extract text from this image: {exc}"

    if not extracted:
        return (
            False,
            "No readable text was found in this image. Please upload a clearer screenshot of printed complaint text.",
        )
    return True, extracted


def classify_and_render_result(text: str, hf_repo_id: str, hf_filename: str) -> None:
    """Validate complaint text, load model, and render predicted category and details."""
    is_valid, error_message = validate_complaint_text(text)
    if not is_valid:
        st.warning(error_message)
        return

    using_local_fallback = False
    if not hf_repo_id:
        try:
            model, label_names = load_local_model_fallback()
            using_local_fallback = True
        except FileNotFoundError:
            st.error(
                "Hugging Face model repository is not configured yet. "
                "Set `HF_REPO_ID` in Streamlit secrets or environment variables "
                "(for example: `username/financial-complaint-svm`)."
            )
            return
    else:
        try:
            model, label_names = load_model_from_hf(hf_repo_id, hf_filename)
        except Exception as exc:
            st.error(
                "Could not load the classification model from Hugging Face Hub. "
                f"Please verify `HF_REPO_ID` (`{hf_repo_id}`) and `HF_MODEL_FILENAME` (`{hf_filename}`). "
                f"Details: {exc}"
            )
            return

    if using_local_fallback:
        st.caption(
            "Preview mode: loaded locally trained Linear SVM model (set `HF_REPO_ID` for Hugging Face Hub)."
        )

    top_preds = compute_top_predictions(
        model, text.strip(), top_k=3, label_names=label_names
    )
    best_label, best_score = top_preds[0]

    st.success(f"**Predicted Category:** {best_label}")
    st.write(
        f"This complaint appears to be about **{best_label}** ({best_score * 100:.1f}% match)."
    )

    if len(top_preds) > 1:
        st.subheader("Closest Category Matches")
        for label, score in top_preds:
            st.write(f"**{label}** — {score * 100:.1f}%")
            st.progress(min(max(score, 0.0), 1.0))

    st.info(
        "**Note:** This tool is meant to help sort complaints faster. "
        "Serious or unclear cases (such as fraud or foreclosure) should still be checked by a person."
    )


def render_app() -> None:
    """Render the responsive Streamlit UI."""
    st.set_page_config(
        page_title="Financial Complaint Classifier",
        page_icon="📑",
        layout="centered",
    )
    apply_custom_theme()

    st.title("Financial Complaint Classifier")
    st.caption(
        "Paste a customer complaint or upload a clear screenshot of a complaint letter to see which financial service or product it is about."
    )

    hf_repo_id = get_config_value("HF_REPO_ID")
    hf_filename = get_config_value("HF_MODEL_FILENAME", "linear_svm_pipeline.joblib")

    if "complaint_input" not in st.session_state:
        st.session_state["complaint_input"] = ""

    def set_sample_text(sample_text: str) -> None:
        st.session_state["complaint_input"] = sample_text

    tab_text, tab_image = st.tabs(["Write / Paste Text", "Upload Image (OCR)"])

    with tab_text:
        st.markdown("**Quick Sample Complaints:**")
        sample_cols = st.columns(len(SAMPLE_COMPLAINTS))
        for col, (label, sample_text) in zip(sample_cols, SAMPLE_COMPLAINTS.items()):
            col.button(
                label,
                key=f"sample_{label}",
                use_container_width=True,
                on_click=set_sample_text,
                args=(sample_text,),
            )

        complaint_text = st.text_area(
            "Complaint Narrative",
            key="complaint_input",
            height=180,
            placeholder=(
                "Example: I noticed an unauthorized charge on my credit card statement and "
                "the bank refused to investigate after I provided proof..."
            ),
        )

        col_submit, col_clear = st.columns([3, 1])
        classify_clicked = col_submit.button("Classify Complaint", type="primary", use_container_width=True)
        col_clear.button("Clear", use_container_width=True, on_click=set_sample_text, args=("",))

        if classify_clicked:
            classify_and_render_result(complaint_text, hf_repo_id, hf_filename)

    with tab_image:
        uploaded_image = st.file_uploader(
            "Upload a clear screenshot or photo of printed complaint text (PNG/JPG)",
            type=["png", "jpg", "jpeg"],
        )
        if uploaded_image is not None:
            st.image(uploaded_image, caption="Uploaded Complaint Image", use_container_width=True)
            if st.button("Read & Classify Image", type="primary", use_container_width=True):
                ocr_ok, ocr_result = extract_text_from_image(uploaded_image.getvalue())
                if not ocr_ok:
                    st.warning(ocr_result)
                else:
                    with st.expander("Text read from image", expanded=True):
                        st.write(ocr_result)
                    classify_and_render_result(ocr_result, hf_repo_id, hf_filename)
        else:
            st.caption("Upload a PNG or JPG screenshot of a bank letter or complaint message to extract and classify its text.")

    with st.expander("Supported Financial Categories (11)", expanded=False):
        st.write(", ".join(DEFAULT_CATEGORIES))


if __name__ == "__main__":
    render_app()
