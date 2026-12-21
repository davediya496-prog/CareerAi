"""ML-based resume career category classifier backed by persisted Scikit-learn artifacts."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from config import Config
from modules.text_preprocessing import normalize_for_ml

logger = logging.getLogger(__name__)


class ResumeClassifier:
    """Loads a trained Scikit-learn classifier and TF-IDF vectorizer to predict career categories."""

    def __init__(
        self,
        model_path: str = Config.CLASSIFIER_MODEL_PATH,
        vectorizer_path: str = Config.VECTORIZER_MODEL_PATH,
        metrics_path: str = Config.MODEL_METRICS_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.vectorizer_path = Path(vectorizer_path)
        self.metrics_path = Path(metrics_path)
        self.model = None
        self.vectorizer = None
        self.metrics: dict[str, Any] = {}
        self.load()

    def load(self) -> bool:
        """Load trained artifacts from disk if available."""
        if not self.model_path.exists() or not self.vectorizer_path.exists():
            logger.warning(
                "Trained model artifacts not found at %s / %s. Run scripts/train_model.py first.",
                self.model_path,
                self.vectorizer_path,
            )
            self.model = None
            self.vectorizer = None
            return False

        self.model = joblib.load(self.model_path)
        self.vectorizer = joblib.load(self.vectorizer_path)
        if self.metrics_path.exists():
            try:
                self.metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Could not parse model metrics JSON: %s", exc)
                self.metrics = {}
        return True

    @property
    def is_ready(self) -> bool:
        return self.model is not None and self.vectorizer is not None

    def get_metrics(self) -> dict[str, Any]:
        """Return measured training/evaluation metrics loaded from model_metrics.json."""
        if self.metrics_path.exists() and not self.metrics:
            try:
                self.metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return self.metrics

    def predict(self, text: str, top_k: int = 3) -> dict[str, Any]:
        """Predict career category and class probabilities for a resume."""
        if not self.is_ready:
            if not self.load():
                raise RuntimeError(
                    "Resume classifier model is not trained yet. "
                    "Execute 'python scripts/train_model.py' to train and save the model."
                )

        cleaned = normalize_for_ml(text, use_spacy=False)
        if not cleaned:
            raise ValueError("Resume text is empty after NLP preprocessing.")

        features = self.vectorizer.transform([cleaned])
        predicted_label = str(self.model.predict(features)[0])

        top_categories: list[dict[str, Any]] = []
        confidence = 0.0

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(features)[0]
            classes = [str(c) for c in self.model.classes_]
            sorted_idx = np.argsort(probs)[::-1]
            confidence = round(float(probs[sorted_idx[0]]) * 100.0, 2)
            for idx in sorted_idx[:top_k]:
                top_categories.append({
                    "category": classes[idx],
                    "probability": round(float(probs[idx]) * 100.0, 2),
                })
        elif hasattr(self.model, "decision_function"):
            scores = self.model.decision_function(features)
            if scores.ndim > 1:
                scores = scores[0]
            exp_scores = np.exp(scores - np.max(scores))
            probs = exp_scores / exp_scores.sum()
            classes = [str(c) for c in self.model.classes_]
            sorted_idx = np.argsort(probs)[::-1]
            confidence = round(float(probs[sorted_idx[0]]) * 100.0, 2)
            for idx in sorted_idx[:top_k]:
                top_categories.append({
                    "category": classes[idx],
                    "probability": round(float(probs[idx]) * 100.0, 2),
                })
        else:
            top_categories.append({"category": predicted_label, "probability": 0.0})

        return {
            "predicted_category": predicted_label,
            "confidence": confidence,
            "top_categories": top_categories,
            "model_name": type(self.model).__name__,
        }
