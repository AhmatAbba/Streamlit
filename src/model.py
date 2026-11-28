"""Model training, evaluation and lexicon-based baselines."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

MODEL_CHOICES = {
    "Logistic Regression": "logreg",
    "Multinomial Naive Bayes": "nb",
    "Linear SVM": "svm",
}


def build_classifier(kind: str):
    if kind == "logreg":
        return LogisticRegression(max_iter=1000, C=1.0, n_jobs=None)
    if kind == "nb":
        return MultinomialNB(alpha=0.5)
    if kind == "svm":
        # Calibrated so we can still show prediction confidence.
        return CalibratedClassifierCV(LinearSVC(C=0.5), cv=3)
    raise ValueError(f"Unknown model kind: {kind}")


def build_pipeline(
    kind: str,
    max_features: int = 20000,
    ngram_max: int = 2,
    min_df: int = 2,
    use_idf: bool = True,
) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=(1, ngram_max),
                    min_df=min_df,
                    sublinear_tf=True,
                    use_idf=use_idf,
                ),
            ),
            ("clf", build_classifier(kind)),
        ]
    )


@dataclass
class TrainResult:
    pipeline: Pipeline
    labels: list[str]
    y_test: np.ndarray
    y_pred: np.ndarray
    y_proba: np.ndarray | None
    metrics: dict
    report: pd.DataFrame
    confusion: np.ndarray
    n_train: int
    n_test: int
    n_features: int
    cv_scores: list[float] = field(default_factory=list)


def train_model(
    texts: pd.Series,
    labels: pd.Series,
    kind: str = "logreg",
    test_size: float = 0.2,
    max_features: int = 20000,
    ngram_max: int = 2,
    min_df: int = 2,
    seed: int = 42,
    cv_folds: int = 0,
) -> TrainResult:
    """Fit a TF-IDF + classifier pipeline and compute evaluation metrics."""
    X = texts.astype(str).values
    y = labels.astype(str).values

    stratify = y if pd.Series(y).value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=stratify
    )

    pipe = build_pipeline(kind, max_features, ngram_max, min_df)
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    classes = list(pipe.classes_)

    y_proba = None
    if hasattr(pipe, "predict_proba"):
        try:
            y_proba = pipe.predict_proba(X_test)
        except Exception:
            y_proba = None

    average = "binary" if len(classes) == 2 else "macro"
    pos_label = "positive" if "positive" in classes else classes[-1]
    kwargs = {"average": average, "zero_division": 0}
    if average == "binary":
        kwargs["pos_label"] = pos_label

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, **kwargs),
        "recall": recall_score(y_test, y_pred, **kwargs),
        "f1": f1_score(y_test, y_pred, **kwargs),
    }

    if y_proba is not None:
        try:
            if len(classes) == 2:
                idx = classes.index(pos_label)
                metrics["roc_auc"] = roc_auc_score(
                    (y_test == pos_label).astype(int), y_proba[:, idx]
                )
            else:
                metrics["roc_auc"] = roc_auc_score(
                    y_test, y_proba, multi_class="ovr", average="macro"
                )
        except Exception:
            pass

    report = pd.DataFrame(
        classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    ).transpose().round(4)

    cv_scores: list[float] = []
    if cv_folds and cv_folds > 1:
        fresh = build_pipeline(kind, max_features, ngram_max, min_df)
        cv_scores = cross_val_score(
            fresh, X, y, cv=cv_folds, scoring="accuracy"
        ).tolist()

    return TrainResult(
        pipeline=pipe,
        labels=classes,
        y_test=y_test,
        y_pred=y_pred,
        y_proba=y_proba,
        metrics=metrics,
        report=report,
        confusion=confusion_matrix(y_test, y_pred, labels=classes),
        n_train=len(X_train),
        n_test=len(X_test),
        n_features=len(pipe.named_steps["tfidf"].get_feature_names_out()),
        cv_scores=cv_scores,
    )


def roc_points(result: TrainResult) -> tuple[np.ndarray, np.ndarray] | None:
    """FPR/TPR for the binary case, or None when not applicable."""
    if result.y_proba is None or len(result.labels) != 2:
        return None
    pos_label = "positive" if "positive" in result.labels else result.labels[-1]
    idx = result.labels.index(pos_label)
    fpr, tpr, _ = roc_curve((result.y_test == pos_label).astype(int), result.y_proba[:, idx])
    return fpr, tpr


def top_features(result: TrainResult, top_n: int = 20) -> pd.DataFrame | None:
    """Most influential words per class, when the estimator exposes weights."""
    clf = result.pipeline.named_steps["clf"]
    vec = result.pipeline.named_steps["tfidf"]
    names = np.array(vec.get_feature_names_out())

    coefs = None
    if hasattr(clf, "coef_"):
        coefs = clf.coef_
    elif hasattr(clf, "feature_log_prob_"):
        probs = clf.feature_log_prob_
        coefs = probs[1:] - probs[0] if probs.shape[0] == 2 else probs

    if coefs is None:
        return None

    rows = []
    if coefs.shape[0] == 1:
        weights = coefs[0]
        order = np.argsort(weights)
        for i in order[-top_n:][::-1]:
            rows.append({"class": result.labels[-1], "feature": names[i], "weight": weights[i]})
        for i in order[:top_n]:
            rows.append({"class": result.labels[0], "feature": names[i], "weight": weights[i]})
    else:
        for ci, cls in enumerate(result.labels):
            order = np.argsort(coefs[ci])[-top_n:][::-1]
            for i in order:
                rows.append({"class": cls, "feature": names[i], "weight": coefs[ci][i]})

    return pd.DataFrame(rows)


def predict_one(pipeline: Pipeline, text: str) -> tuple[str, dict]:
    """Predict a single string, returning the label and per-class probabilities."""
    label = pipeline.predict([text])[0]
    scores: dict[str, float] = {}
    if hasattr(pipeline, "predict_proba"):
        try:
            proba = pipeline.predict_proba([text])[0]
            scores = {c: float(p) for c, p in zip(pipeline.classes_, proba)}
        except Exception:
            scores = {}
    return label, scores


# --------------------------------------------------------------------------
# Lexicon baselines (no training required)
# --------------------------------------------------------------------------
_VADER = None


def get_vader():
    global _VADER
    if _VADER is None:
        from nltk.sentiment.vader import SentimentIntensityAnalyzer

        try:
            _VADER = SentimentIntensityAnalyzer()
        except LookupError:
            import nltk

            nltk.download("vader_lexicon", quiet=True)
            _VADER = SentimentIntensityAnalyzer()
    return _VADER


def vader_sentiment(text: str) -> tuple[str, float]:
    score = get_vader().polarity_scores(str(text))["compound"]
    if score >= 0.05:
        return "positive", score
    if score <= -0.05:
        return "negative", score
    return "neutral", score


def textblob_sentiment(text: str) -> tuple[str, float]:
    from textblob import TextBlob

    polarity = TextBlob(str(text)).sentiment.polarity
    if polarity > 0.05:
        return "positive", polarity
    if polarity < -0.05:
        return "negative", polarity
    return "neutral", polarity
