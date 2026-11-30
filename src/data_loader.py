"""Dataset discovery, loading and schema detection.

Built to swallow whatever an Amazon-reviews CSV/JSON from Kaggle looks like:
column names differ wildly between datasets, so we auto-detect the review
text column and the rating/label column instead of hard-coding them.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SUPPORTED_SUFFIXES = {".csv", ".tsv", ".json", ".jsonl", ".zip"}

# Ordered by preference - first match wins.
TEXT_COLUMN_CANDIDATES = [
    "reviews.text",
    "review_text",
    "reviewtext",
    "review_body",
    "verified_reviews",
    "text",
    "review",
    "reviews",
    "content",
    "body",
    "comment",
    "comments",
    "feedback",
    "summary",
    "reviews.title",
    "title",
]

RATING_COLUMN_CANDIDATES = [
    "reviews.rating",
    "star_rating",
    "overall",
    "score",
    "rating",
    "ratings",
    "stars",
]

LABEL_COLUMN_CANDIDATES = [
    "sentiment",
    "label",
    "polarity",
    "class",
    "target",
    "category",
]

SENTIMENT_ORDER = ["negative", "neutral", "positive"]


# --------------------------------------------------------------------------
# Discovery
# --------------------------------------------------------------------------
def list_local_datasets(data_dir: Path | str = DATA_DIR) -> list[Path]:
    """Return every dataset-looking file sitting in the data directory."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        return []
    files = [
        p
        for p in sorted(data_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    ]
    # Biggest file first - usually the real dataset rather than a sample.
    return sorted(files, key=lambda p: p.stat().st_size, reverse=True)


def describe_file(path: Path) -> str:
    size_mb = path.stat().st_size / (1024 * 1024)
    return f"{path.name}  ({size_mb:,.1f} MB)"


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _read_json_any(handle_or_path, nrows: int | None) -> pd.DataFrame:
    """Read either a JSON array or newline-delimited JSON."""
    try:
        df = pd.read_json(handle_or_path, lines=True, nrows=nrows)
        if len(df.columns):
            return df
    except Exception:
        pass

    if hasattr(handle_or_path, "seek"):
        handle_or_path.seek(0)

    try:
        df = pd.read_json(handle_or_path)
    except Exception:
        if hasattr(handle_or_path, "seek"):
            handle_or_path.seek(0)
            raw = handle_or_path.read()
        else:
            raw = Path(handle_or_path).read_text(encoding="utf-8", errors="replace")
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        payload = json.loads(raw)
        if isinstance(payload, dict):
            for value in payload.values():
                if isinstance(value, list):
                    payload = value
                    break
        df = pd.DataFrame(payload)

    return df.head(nrows) if nrows else df


def load_dataset(source, nrows: int | None = None) -> pd.DataFrame:
    """Load a CSV / TSV / JSON / JSONL / zipped-CSV into a DataFrame.

    ``source`` is either a filesystem path or a Streamlit UploadedFile.
    ``nrows`` caps the rows read, which keeps 500k-row Kaggle dumps usable.
    """
    name = getattr(source, "name", str(source))
    suffix = Path(name).suffix.lower()

    if suffix == ".zip":
        zf = zipfile.ZipFile(source)
        inner = [
            n
            for n in zf.namelist()
            if Path(n).suffix.lower() in {".csv", ".tsv", ".json", ".jsonl"}
        ]
        if not inner:
            raise ValueError(f"No CSV/JSON file found inside {name}")
        target = inner[0]
        with zf.open(target) as fh:
            if Path(target).suffix.lower() in {".json", ".jsonl"}:
                return _read_json_any(fh, nrows)
            return pd.read_csv(fh, nrows=nrows, on_bad_lines="skip", encoding_errors="replace")

    if suffix in {".json", ".jsonl"}:
        return _read_json_any(source, nrows)

    sep = "\t" if suffix == ".tsv" else ","
    return pd.read_csv(
        source,
        sep=sep,
        nrows=nrows,
        on_bad_lines="skip",
        encoding_errors="replace",
        low_memory=False,
    )


# --------------------------------------------------------------------------
# Schema detection
# --------------------------------------------------------------------------
def _normalise(col: str) -> str:
    return str(col).strip().lower().replace(" ", "_")


def detect_text_column(df: pd.DataFrame) -> str | None:
    lookup = {_normalise(c): c for c in df.columns}

    for candidate in TEXT_COLUMN_CANDIDATES:
        key = _normalise(candidate)
        if key in lookup:
            col = lookup[key]
            if df[col].dtype == object:
                return col

    # Fallback: the object column with the longest average string.
    best, best_len = None, 0.0
    for col in df.columns:
        if df[col].dtype != object:
            continue
        sample = df[col].dropna().astype(str).head(500)
        if sample.empty:
            continue
        avg = sample.str.len().mean()
        if avg > best_len and avg >= 20:
            best, best_len = col, avg
    return best


def detect_rating_column(df: pd.DataFrame) -> str | None:
    lookup = {_normalise(c): c for c in df.columns}
    for candidate in RATING_COLUMN_CANDIDATES:
        key = _normalise(candidate)
        if key in lookup:
            col = lookup[key]
            values = pd.to_numeric(df[col], errors="coerce").dropna()
            if not values.empty and values.between(0, 10).mean() > 0.9:
                return col
    return None


def detect_label_column(df: pd.DataFrame) -> str | None:
    lookup = {_normalise(c): c for c in df.columns}
    for candidate in LABEL_COLUMN_CANDIDATES:
        key = _normalise(candidate)
        if key in lookup:
            col = lookup[key]
            if df[col].nunique(dropna=True) <= 10:
                return col
    return None


# --------------------------------------------------------------------------
# Label construction
# --------------------------------------------------------------------------
def rating_to_sentiment(value, neutral_band: tuple[float, float] = (3.0, 3.0)) -> str | None:
    """Map a star rating to negative / neutral / positive."""
    try:
        rating = float(value)
    except (TypeError, ValueError):
        return None
    low, high = neutral_band
    if rating < low:
        return "negative"
    if rating > high:
        return "positive"
    return "neutral"


def normalise_label(value) -> str | None:
    """Map an existing label column onto our three sentiment names."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip().lower()
    if text in {"positive", "pos", "p", "good", "true", "happy", "1", "1.0"}:
        return "positive"
    if text in {"negative", "neg", "bad", "false", "sad", "0", "0.0", "-1", "-1.0"}:
        return "negative"
    if text in {"neutral", "neu", "mixed", "2", "2.0"}:
        return "neutral"
    return None


def build_working_frame(
    df: pd.DataFrame,
    text_col: str,
    label_source: str,
    label_col: str | None = None,
    rating_col: str | None = None,
    neutral_band: tuple[float, float] = (3.0, 3.0),
    drop_neutral: bool = True,
    min_chars: int = 3,
) -> pd.DataFrame:
    """Reduce an arbitrary review dataset to ``text`` + ``sentiment`` columns.

    ``label_source`` is either ``"rating"`` (derive from stars) or ``"label"``
    (an existing sentiment column).
    """
    work = pd.DataFrame()
    work["text"] = df[text_col].astype(str)
    if rating_col and rating_col in df.columns:
        work["rating"] = pd.to_numeric(df[rating_col], errors="coerce")

    if label_source == "lexicon":
        work["sentiment"] = lexicon_labels(work["text"])
    elif label_source == "rating":
        if not rating_col:
            raise ValueError("A rating column is required to derive sentiment.")
        work["sentiment"] = work["rating"].map(
            lambda v: rating_to_sentiment(v, neutral_band)
        )
    else:
        if not label_col:
            raise ValueError("A label column is required.")
        work["sentiment"] = df[label_col].map(normalise_label)
        if work["sentiment"].isna().all():
            # Unrecognised vocabulary - keep the raw values as the classes.
            work["sentiment"] = df[label_col].astype(str).str.strip().str.lower()

    work = work.dropna(subset=["text", "sentiment"])
    work = work[work["text"].str.strip().str.len() >= min_chars]
    work = work[~work["text"].str.lower().isin({"nan", "none", "null"})]

    if drop_neutral:
        work = work[work["sentiment"] != "neutral"]

    work["char_count"] = work["text"].str.len()
    work["word_count"] = work["text"].str.split().str.len()

    return work.reset_index(drop=True)


def explode_reviews(
    df: pd.DataFrame,
    text_col: str,
    min_chars: int = 25,
    carry: list[str] | None = None,
) -> pd.DataFrame:
    """Split comma-joined review blobs into one row per review snippet.

    The Kaggle *Amazon Sales Dataset* stores ~8 reviews per product packed
    into a single ``review_content`` cell, separated by commas. One row per
    product gives only 1,465 documents; exploding gives ~15,000 usable ones.
    Individual reviews also contain commas, so short fragments are dropped
    rather than trusted - what survives are coherent sentiment-bearing
    sentences.
    """
    carry = [c for c in (carry or []) if c in df.columns and c != text_col]
    keep = [text_col] + carry

    out = df[keep].copy()
    out[text_col] = out[text_col].astype(str).str.split(",")
    out = out.explode(text_col)
    out[text_col] = out[text_col].str.strip()

    # Drop embedded image links and over-split noise.
    out = out[~out[text_col].str.startswith(("http://", "https://"))]
    out = out[out[text_col].str.len() >= min_chars]

    return out.reset_index(drop=True)


def lexicon_labels(texts: pd.Series, progress=None) -> pd.Series:
    """Label each review with VADER - used when no per-review rating exists.

    Three things keep this fast on ~15k reviews. The analyser is built once
    rather than looked up per row; scoring runs over a plain Python list
    instead of iterating a pandas Series; and only *distinct* texts are
    scored, since review snippets repeat ("Good product", "Value for money")
    and duplicates are a fifth of the corpus. Together these turn ~14s into
    roughly 2s.
    """
    from .model import get_vader

    analyser = get_vader()

    def label(text: str) -> str:
        score = analyser.polarity_scores(text)["compound"]
        if score >= 0.05:
            return "positive"
        if score <= -0.05:
            return "negative"
        return "neutral"

    unique = pd.unique(texts.astype(str))
    total = len(unique)
    lookup: dict[str, str] = {}
    for i, text in enumerate(unique.tolist()):
        lookup[text] = label(text)
        if progress is not None and total and i % 1000 == 0:
            progress(min(i / total, 1.0))
    if progress is not None:
        progress(1.0)

    return texts.astype(str).map(lookup)


def class_balance(work: pd.DataFrame) -> pd.DataFrame:
    counts = work["sentiment"].value_counts()
    out = counts.rename_axis("sentiment").reset_index(name="count")
    out["percent"] = (out["count"] / out["count"].sum() * 100).round(2)
    order = {name: i for i, name in enumerate(SENTIMENT_ORDER)}
    out["_o"] = out["sentiment"].map(lambda s: order.get(s, 99))
    return out.sort_values("_o").drop(columns="_o").reset_index(drop=True)


def balance_classes(work: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Downsample every class to the size of the smallest one."""
    smallest = work["sentiment"].value_counts().min()
    frames = [
        grp.sample(n=smallest, random_state=seed)
        for _, grp in work.groupby("sentiment", sort=False)
    ]
    return pd.concat(frames).sample(frac=1, random_state=seed).reset_index(drop=True)
