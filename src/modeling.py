"""Reusable modeling components, pipeline builders, and scoring helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.text_utils import preprocess_text


class TextCleaner(BaseEstimator, TransformerMixin):
    """Stateless scikit-learn transformer applying deterministic AG News text cleanup."""

    def fit(self, X: Any, y: Any = None) -> "TextCleaner":
        return self

    def transform(self, X: Any) -> list[str]:
        return [preprocess_text(t) for t in X]


def build_feature_extractor(
    feature_mode: str,
    word_min_df: int,
    char_min_df: int,
    word_max_features: int | None = 250_000,
    char_max_features: int | None = 250_000,
) -> TfidfVectorizer | FeatureUnion:
    """Create sparse TF-IDF feature extractor ('word_1_2' or 'word_1_2_char_wb_3_5')."""
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=word_min_df,
        max_features=word_max_features,
        sublinear_tf=True,
        lowercase=True,
        token_pattern=r"(?u)\b\w+\b",
        dtype=np.float64,
    )
    if feature_mode == "word_1_2":
        return word_vec
    if feature_mode == "word_1_2_char_wb_3_5":
        char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=char_min_df,
            max_features=char_max_features,
            sublinear_tf=True,
            lowercase=True,
            dtype=np.float64,
        )
        return FeatureUnion(
            transformer_list=[
                ("word", word_vec),
                ("char_wb", char_vec),
            ]
        )
    raise ValueError(f"Unknown feature_mode: {feature_mode}")


def build_baseline_pipeline(
    alpha: float = 1.0,
    word_min_df: int = 2,
    word_max_features: int | None = 250_000,
) -> Pipeline:
    """Build MultinomialNB baseline pipeline with word (1, 2) TF-IDF."""
    features = build_feature_extractor(
        feature_mode="word_1_2",
        word_min_df=word_min_df,
        char_min_df=word_min_df,
        word_max_features=word_max_features,
    )
    clf = MultinomialNB(alpha=alpha)
    return Pipeline([("cleaner", TextCleaner()), ("features", features), ("clf", clf)])


def build_svm_pipeline(
    feature_mode: str,
    c_value: float,
    seed: int,
    word_min_df: int = 2,
    char_min_df: int = 5,
    word_max_features: int | None = 250_000,
    char_max_features: int | None = 250_000,
) -> Pipeline:
    """Build LinearSVC pipeline with word or word+char TF-IDF."""
    features = build_feature_extractor(
        feature_mode=feature_mode,
        word_min_df=word_min_df,
        char_min_df=char_min_df,
        word_max_features=word_max_features,
        char_max_features=char_max_features,
    )
    clf = LinearSVC(C=c_value, random_state=seed, max_iter=3000)
    return Pipeline([("cleaner", TextCleaner()), ("features", features), ("clf", clf)])


def predict_with_scores(
    pipeline: Pipeline,
    texts: list[str],
    label_names: list[str],
) -> tuple[np.ndarray, np.ndarray, str]:
    """Run predictions and return (pred_ids, score_matrix, score_type)."""
    pred_ids = pipeline.predict(texts)
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "decision_function"):
        scores = np.asarray(pipeline.decision_function(texts), dtype=float)
        score_type = "svm_decision_margin"
    elif hasattr(clf, "predict_proba"):
        scores = np.asarray(pipeline.predict_proba(texts), dtype=float)
        score_type = "class_probability"
    else:
        raise AttributeError(f"Classifier {type(clf).__name__} has neither decision_function nor predict_proba")
    if scores.ndim == 1:
        scores = scores[:, None]
    if scores.shape[1] != len(label_names):
        raise ValueError(f"Expected {len(label_names)} score columns, got {scores.shape[1]}")
    return pred_ids, scores, score_type


def explain_linear_prediction(
    pipeline: Pipeline,
    text: str,
    pred_id: int,
    top_k: int = 10,
) -> list[dict[str, float | str]]:
    """Extract top positive contributing TF-IDF features for a single linear prediction."""
    cleaner = pipeline.named_steps["cleaner"]
    features = pipeline.named_steps["features"]
    clf = pipeline.named_steps["clf"]
    cleaned = cleaner.transform([text])
    X = features.transform(cleaned)

    if hasattr(features, "get_feature_names_out"):
        feat_names = features.get_feature_names_out()
    else:
        feat_names = np.asarray([f"f_{i}" for i in range(X.shape[1])])

    if hasattr(clf, "coef_"):
        weights = clf.coef_[pred_id]
    elif hasattr(clf, "feature_log_prob_"):
        weights = clf.feature_log_prob_[pred_id]
    else:
        return []

    row = X.tocoo()
    contributions = []
    for col_idx, tfidf_val in zip(row.col, row.data):
        contrib = float(tfidf_val * weights[col_idx])
        contributions.append((contrib, str(feat_names[col_idx]), float(tfidf_val)))

    contributions.sort(key=lambda item: item[0], reverse=True)
    return [
        {"feature": name, "contribution": round(contrib, 5), "tfidf": round(val, 5)}
        for contrib, name, val in contributions[:top_k]
    ]
