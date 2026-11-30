"""Text cleaning pipeline for review data."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Negations carry sentiment - never strip them even though they are stopwords.
KEEP_WORDS = {
    "no", "not", "nor", "never", "none", "nothing", "nowhere", "neither",
    "cannot", "cant", "wont", "dont", "doesnt", "didnt", "isnt", "wasnt",
    "arent", "werent", "hasnt", "havent", "hadnt", "shouldnt", "wouldnt",
    "couldnt", "very", "too", "but", "against", "only",
}

STOPWORDS = (set(ENGLISH_STOP_WORDS) | {"br", "amazon", "product"}) - KEEP_WORDS

HTML_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
NON_ALPHA_RE = re.compile(r"[^a-z\s']")
MULTISPACE_RE = re.compile(r"\s+")
REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")

CONTRACTIONS = {
    "won't": "will not", "can't": "can not", "n't": " not",
    "'re": " are", "'s": " is", "'d": " would", "'ll": " will",
    "'t": " not", "'ve": " have", "'m": " am",
}


@dataclass
class CleanConfig:
    lowercase: bool = True
    strip_html: bool = True
    strip_urls: bool = True
    expand_contractions: bool = True
    remove_punctuation: bool = True
    remove_numbers: bool = True
    remove_stopwords: bool = True
    squash_repeats: bool = True
    min_token_len: int = 2


def clean_text(text: str, cfg: CleanConfig) -> str:
    """Apply the configured cleaning steps to a single review."""
    if text is None:
        return ""
    out = str(text)

    if cfg.strip_html:
        out = HTML_RE.sub(" ", out)
    if cfg.strip_urls:
        out = URL_RE.sub(" ", out)
        out = EMAIL_RE.sub(" ", out)
    if cfg.lowercase:
        out = out.lower()
    if cfg.expand_contractions:
        for pattern, replacement in CONTRACTIONS.items():
            out = out.replace(pattern, replacement)
    if cfg.squash_repeats:
        out = REPEAT_CHAR_RE.sub(r"\1\1", out)
    if cfg.remove_punctuation or cfg.remove_numbers:
        # NON_ALPHA_RE already drops digits and punctuation together.
        out = out.lower() if not cfg.lowercase else out
        out = NON_ALPHA_RE.sub(" ", out)
    out = out.replace("'", "")

    tokens = MULTISPACE_RE.sub(" ", out).strip().split()
    if cfg.remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if cfg.min_token_len > 1:
        tokens = [t for t in tokens if len(t) >= cfg.min_token_len]

    return " ".join(tokens)


def clean_series(series: pd.Series, cfg: CleanConfig) -> pd.Series:
    return series.astype(str).map(lambda s: clean_text(s, cfg))


def tokenize_preview(text: str, cfg: CleanConfig) -> tuple[list[str], list[str]]:
    """Return (kept, dropped) tokens for the feature-inspection panel.

    Runs the same normalisation as ``clean_text`` but stops before the
    stopword and length filters, so the UI can show which tokens the
    vectoriser actually sees and which were discarded.
    """
    normalised = clean_text(text, replace(cfg, remove_stopwords=False, min_token_len=1))
    kept, dropped = [], []
    for token in normalised.split():
        is_stop = cfg.remove_stopwords and token in STOPWORDS
        is_short = cfg.min_token_len > 1 and len(token) < cfg.min_token_len
        (dropped if (is_stop or is_short) else kept).append(token)
    return kept, dropped


def cleaning_steps(cfg: CleanConfig) -> list[str]:
    """Human-readable list of the enabled steps, for display in the UI."""
    steps = []
    if cfg.strip_html:
        steps.append("Remove HTML tags (`<br />` etc.)")
    if cfg.strip_urls:
        steps.append("Remove URLs and e-mail addresses")
    if cfg.lowercase:
        steps.append("Lowercase")
    if cfg.expand_contractions:
        steps.append("Expand contractions (`don't` -> `do not`)")
    if cfg.squash_repeats:
        steps.append("Squash repeated characters (`sooooo` -> `soo`)")
    if cfg.remove_punctuation:
        steps.append("Remove punctuation")
    if cfg.remove_numbers:
        steps.append("Remove numbers")
    if cfg.remove_stopwords:
        steps.append("Remove stopwords (negations kept on purpose)")
    if cfg.min_token_len > 1:
        steps.append(f"Drop tokens shorter than {cfg.min_token_len} characters")
    return steps


def top_ngrams(texts: pd.Series, ngram: int = 1, top_n: int = 20) -> pd.DataFrame:
    """Most frequent n-grams in a corpus, as a tidy frame."""
    from sklearn.feature_extraction.text import CountVectorizer

    corpus = [t for t in texts.astype(str) if t.strip()]
    if not corpus:
        return pd.DataFrame(columns=["ngram", "count"])

    vec = CountVectorizer(ngram_range=(ngram, ngram), max_features=5000)
    try:
        matrix = vec.fit_transform(corpus)
    except ValueError:
        return pd.DataFrame(columns=["ngram", "count"])

    counts = matrix.sum(axis=0).A1
    frame = pd.DataFrame({"ngram": vec.get_feature_names_out(), "count": counts})
    return frame.sort_values("count", ascending=False).head(top_n).reset_index(drop=True)
