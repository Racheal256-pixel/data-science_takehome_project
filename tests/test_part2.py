"""Unit tests for Part 2: input validation, prediction scoring, and SVM training/error export."""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import pytesseract

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import compute_top_predictions, extract_text_from_image, validate_complaint_text
from src.train_svm import build_svm_pipeline, compute_metrics, export_error_analysis


class TestInputValidation(unittest.TestCase):
    def test_rejects_empty_and_whitespace(self) -> None:
        for text in ["", "   ", "\n\t  "]:
            valid, msg = validate_complaint_text(text)
            self.assertFalse(valid)
            self.assertTrue(len(msg) > 0)

    def test_rejects_too_short_and_non_words(self) -> None:
        for text in ["short", "12345678901234567890", "!!!! ???? .... ----", "aaaa aaaa aaaa aaaa"]:
            valid, _ = validate_complaint_text(text)
            self.assertFalse(valid, f"Expected invalid for: {text!r}")

    def test_rejects_oversized_input(self) -> None:
        valid, msg = validate_complaint_text("word " * 4000)
        self.assertFalse(valid)
        self.assertIn("limit", msg.lower())

    def test_accepts_valid_complaint(self) -> None:
        valid, msg = validate_complaint_text(
            "My credit card issuer charged a late fee even though I paid on time."
        )
        self.assertTrue(valid)
        self.assertEqual(msg, "")


class TestSvmPipelineAndPredictions(unittest.TestCase):
    def test_svm_pipeline_training_scoring_and_error_export(self) -> None:
        texts = pd.Series(
            [
                "Unauthorized credit card charge and bank refused dispute",
                "Credit card annual fee charged after closing my card account",
                "Debt collector calling my workplace repeatedly about old medical bill",
                "Collection agency refuses written debt validation notice",
                "Mortgage servicer misapplied escrow payment and added late fee",
                "Wrong foreclosure notice sent by mortgage servicing company",
            ]
        )
        labels = pd.Series(
            [
                "Credit card",
                "Credit card",
                "Debt collection",
                "Debt collection",
                "Mortgage",
                "Mortgage",
            ]
        )

        pipeline = build_svm_pipeline(c_value=1.0, max_features=500, ngram_max=2)
        pipeline.fit(texts, labels)

        preds = pipeline.predict(texts)
        metrics = compute_metrics(labels, preds, "TF-IDF + Linear SVM")
        self.assertGreaterEqual(metrics["accuracy"], 0.8)

        top_preds = compute_top_predictions(pipeline, "Debt collector keeps calling me", top_k=3)
        self.assertEqual(len(top_preds), 3)
        self.assertAlmostEqual(sum(score for _, score in top_preds), 1.0, places=5)

        # Force one mismatch to verify error analysis export
        forced_preds = np.array(preds, copy=True)
        forced_preds[0] = "Mortgage"
        with TemporaryDirectory() as tmp_dir:
            out_csv = Path(tmp_dir) / "errors.csv"
            count = export_error_analysis(texts, labels, forced_preds, pipeline, out_csv)
            self.assertEqual(count, 1)
            df = pd.read_csv(out_csv)
            self.assertEqual(len(df), 1)
            self.assertEqual(df.loc[0, "predicted_label"], "Mortgage")


class TestImageOcrExtraction(unittest.TestCase):
    def _sample_png_bytes(self) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (80, 30), color="white").save(buf, format="PNG")
        return buf.getvalue()

    def test_rejects_empty_and_corrupt_image_bytes(self) -> None:
        ok_empty, _ = extract_text_from_image(b"")
        self.assertFalse(ok_empty)
        ok_bad, _ = extract_text_from_image(b"not-an-image")
        self.assertFalse(ok_bad)

    def test_extracts_text_and_handles_missing_tesseract(self) -> None:
        png_bytes = self._sample_png_bytes()
        with patch("app.pytesseract.image_to_string", return_value="Unauthorized charge on my credit card"):
            ok, text = extract_text_from_image(png_bytes)
            self.assertTrue(ok)
            self.assertIn("credit card", text)

        with patch(
            "app.pytesseract.image_to_string",
            side_effect=pytesseract.TesseractNotFoundError(),
        ):
            ok_missing, msg = extract_text_from_image(png_bytes)
            self.assertFalse(ok_missing)
            self.assertIn("tesseract", msg.lower())


if __name__ == "__main__":
    unittest.main()
