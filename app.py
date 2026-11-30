"""Sentiment Analysis on Amazon Product Reviews - Streamlit application.

Assignment deliverable: load a Kaggle reviews dataset, explore it, clean the
text, train a sentiment classifier, evaluate it, and predict on new input.

The app is organised as five tabs over a single always-ready model: the
classifier trains on first load (cached) so Live Analysis works immediately
rather than requiring a manual training step.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import streamlit as st

from src import data_loader as dl
from src import model as ml
from src import preprocessing as prep
from src import theme
from src import viz

APP_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = APP_DIR / "amazon.csv"

st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)
theme.inject_css()

PRESETS = [
    ("Positive", "Wow! Absolutely fantastic cable — charges fast and feels premium."),
    ("Negative", "Worst customer service ever. The product broke within a week."),
    ("Neutral", "Standard packaging, average build, arrived on the expected date."),
    ("Double negative", "Not bad at all, I wouldn't say I'm disappointed with it."),
    ("Negation trap", "This product is not good at all, I would not recommend it."),
]


# ==========================================================================
# Cached layers
# ==========================================================================
@st.cache_data(show_spinner=False)
def cached_load(path_str: str, nrows: int | None) -> pd.DataFrame:
    return dl.load_dataset(path_str, nrows=nrows)


@st.cache_data(show_spinner=False)
def cached_load_upload(blob: bytes, name: str, nrows: int | None) -> pd.DataFrame:
    buffer = io.BytesIO(blob)
    buffer.name = name
    return dl.load_dataset(buffer, nrows=nrows)


@st.cache_data(show_spinner="Preparing reviews…")
def build_work(
    raw_df: pd.DataFrame, text_col: str, split: bool, min_chars: int,
    label_source: str, rating_col: str | None, label_col: str | None,
    neutral_band: tuple, drop_neutral: bool,
) -> pd.DataFrame:
    frame = raw_df
    carry = [c for c in (rating_col, label_col, "product_name", "category") if c]
    if split:
        frame = dl.explode_reviews(frame, text_col, min_chars=min_chars, carry=carry)
    return dl.build_working_frame(
        frame, text_col=text_col, label_source=label_source, label_col=label_col,
        rating_col=rating_col, neutral_band=neutral_band, drop_neutral=drop_neutral,
        min_chars=max(min_chars if split else 3, 3),
    )


@st.cache_data(show_spinner=False)
def cached_clean(texts: pd.Series, cfg_key: tuple) -> pd.Series:
    return prep.clean_series(texts, prep.CleanConfig(*cfg_key))


@st.cache_data(show_spinner=False)
def cached_ngrams(texts: pd.Series, n: int, top: int) -> pd.DataFrame:
    return prep.top_ngrams(texts, n, top)


@st.cache_data(show_spinner=False)
def cached_wordcloud(texts: pd.Series, sentiment: str) -> bytes | None:
    # Streamlit renders every tab body on each rerun, so without this the
    # word clouds would rebuild whenever any widget changes.
    return viz.wordcloud_png(texts, sentiment)


@st.cache_resource(show_spinner="Training classifier…")
def train_cached(
    _texts: pd.Series, _labels: pd.Series, kind: str, cache_key: str,
    test_size: float = 0.2, max_features: int = 20000,
    ngram_max: int = 2, min_df: int = 2,
):
    """Train once per (data, hyper-parameter) combination.

    ``cache_resource`` rather than ``cache_data``: the result holds a fitted
    sklearn pipeline, which should be shared rather than pickled per session.

    The underscore prefix tells Streamlit not to hash the corpus - hashing
    15k strings on every rerun costs more than the lookup saves. ``cache_key``
    carries the cheap identity of that corpus instead.
    """
    return ml.train_model(
        _texts, _labels, kind=kind, test_size=test_size,
        max_features=max_features, ngram_max=ngram_max, min_df=min_df,
    )


def state(key, default=None):
    return st.session_state.get(key, default)


# ==========================================================================
# Sidebar - classifier settings
# ==========================================================================
with st.sidebar:
    st.markdown("## Classifier Settings")

    model_name = st.selectbox(
        "Active Model", list(ml.MODEL_CHOICES),
        help="The estimator fitted on TF-IDF features. Switching retrains "
             "(cached, so switching back is instant).",
    )

    vocab_slot = st.empty()  # filled once the model exists

    st.divider()
    st.markdown("**Preprocessing**")

    remove_stopwords = st.checkbox(
        "Filter stopwords (preserve negations)", value=True,
        help="Removes common filler words. Negations such as not / never / "
             "isn't are whitelisted, since dropping them would turn "
             "“not good” into “good” and flip the label.",
    )
    show_inspection = st.checkbox("Show preprocessing inspection", value=True)

    clean_cfg = prep.CleanConfig(remove_stopwords=remove_stopwords)
    st.session_state["clean_cfg"] = clean_cfg

    st.divider()
    st.markdown("**Test Presets**")
    st.caption("Click to evaluate sample inputs:")
    for label, sample in PRESETS:
        if st.button(f"{label}: “{sample[:34]}…”", key=f"preset_{label}",
                     use_container_width=True):
            st.session_state["input_text"] = sample

    st.divider()
    with st.expander("Data source & labelling", expanded=False):
        local_files = dl.list_local_datasets(APP_DIR / "data")
        if DEFAULT_DATASET.exists():
            local_files.append(DEFAULT_DATASET)
        local_files = list(dict.fromkeys(local_files))

        source_mode = st.radio("Source", ["Local file", "Upload"], horizontal=True)
        row_cap = st.select_slider(
            "Rows to read", options=[1_000, 5_000, 25_000, 100_000, 0], value=0,
            format_func=lambda v: "All rows" if v == 0 else f"{v:,}",
        )
        nrows = None if row_cap == 0 else row_cap

        raw: pd.DataFrame | None = None
        source_name = ""
        text_col = rating_col = label_col = None
        label_source = "lexicon"
        label_choice = "Lexicon (VADER)"
        split_reviews, min_chars, drop_neutral = False, 3, False
        neutral_band = (3.0, 3.0)

        if source_mode == "Local file" and local_files:
            idx = st.selectbox("File", range(len(local_files)),
                               format_func=lambda i: dl.describe_file(local_files[i]))
            picked = local_files[idx]
            source_name = picked.name
            try:
                raw = cached_load(str(picked), nrows)
            except Exception as exc:
                st.error(f"Could not read file: {exc}")
        elif source_mode == "Upload":
            upload = st.file_uploader("Reviews file",
                                      type=["csv", "tsv", "json", "jsonl", "zip"])
            if upload is not None:
                source_name = upload.name
                try:
                    raw = cached_load_upload(upload.getvalue(), upload.name, nrows)
                except Exception as exc:
                    st.error(f"Could not read upload: {exc}")

        # Column mapping lives in the same expander, below the source picker,
        # because it can only be offered once a file has actually loaded.
        cols = list(raw.columns) if raw is not None else []
        if raw is not None:
            auto_text = dl.detect_text_column(raw)
            auto_rating = dl.detect_rating_column(raw)
            auto_label = dl.detect_label_column(raw)

            text_col = st.selectbox(
                "Review text column", cols,
                index=cols.index(auto_text) if auto_text in cols else 0,
            )
            blob_like = raw[text_col].astype(str).str.count(",").median() >= 3
            split_reviews = st.checkbox("Split multi-review cells", value=bool(blob_like))
            min_chars = st.slider("Min review length", 10, 80, 25, 5) if split_reviews else 3

            label_choice = st.selectbox(
                "Sentiment label from",
                ["Lexicon (VADER)", "Star rating", "Existing label column"],
                index=0 if auto_label is None else 2,
            )
            if label_choice == "Star rating":
                rating_col = st.selectbox(
                    "Rating column", cols,
                    index=cols.index(auto_rating) if auto_rating in cols else 0,
                )
                neutral_band = st.slider("Neutral band", 1.0, 5.0, (3.0, 4.0), 0.1)
            elif label_choice == "Existing label column":
                label_col = st.selectbox(
                    "Label column", cols,
                    index=cols.index(auto_label) if auto_label in cols else 0,
                )
            else:
                rating_col = auto_rating

            label_source = {"Lexicon (VADER)": "lexicon", "Star rating": "rating",
                            "Existing label column": "label"}[label_choice]
            drop_neutral = st.checkbox("Drop neutral class (binary task)", value=False)

if raw is None:
    theme.page_header(
        "Sentiment Analysis",
        "No dataset loaded. Place a reviews <code>.csv</code> or <code>.json</code> "
        "in this folder (or <code>data/</code>), or upload one from the sidebar.",
    )
    st.stop()

try:
    work = build_work(raw, text_col, split_reviews, min_chars, label_source,
                      rating_col, label_col, neutral_band, drop_neutral)
except Exception as exc:
    st.error(f"Could not build the working dataset: {exc}")
    st.stop()

if work.empty:
    st.error("No reviews survived the current settings. Loosen the filters in the sidebar.")
    st.stop()

balance = dl.class_balance(work)
cleaned = cached_clean(work["text"], tuple(clean_cfg.__dict__.values()))
valid = cleaned.str.strip() != ""

if work.loc[valid, "sentiment"].nunique() < 2:
    st.error("Need at least two sentiment classes to train. Adjust the sidebar settings.")
    st.stop()

# Cheap identity for the corpus: anything that changes it changes this string.
corpus_key = "|".join(
    str(x) for x in (source_name, text_col, split_reviews, min_chars,
                     label_source, rating_col, label_col, neutral_band,
                     drop_neutral, remove_stopwords, int(valid.sum()))
)
result = train_cached(
    cleaned[valid], work.loc[valid, "sentiment"],
    ml.MODEL_CHOICES[model_name], corpus_key,
)

vocab_slot.caption(f"Vocabulary: {result.n_features:,} n-gram features")


# ==========================================================================
# Header + tabs
# ==========================================================================
theme.page_header(
    "Sentiment Analysis",
    "Natural Language Processing system using text normalization, "
    "negation-aware TF-IDF vectorization, and multi-model supervised "
    "classification.",
)

tab_live, tab_batch, tab_eval, tab_data, tab_docs = st.tabs(
    ["Live Analysis", "Batch Processing", "Model Evaluation",
     "Dataset Explorer", "Documentation"]
)


# ==========================================================================
# Live Analysis
# ==========================================================================
with tab_live:
    left, right = st.columns(2, gap="large")

    with left:
        theme.section("Input Text")
        text = st.text_area(
            "Review text", key="input_text", height=150,
            label_visibility="collapsed",
            placeholder="Type or paste a product review…",
        )
        words = len(text.split())
        st.caption(f"{words} words • {len(text)} characters")

    with right:
        theme.section("Prediction Result")
        if not text.strip():
            theme.note("Enter text on the left, or pick a preset from the sidebar.", "info")
        else:
            cleaned_input = prep.clean_text(text, clean_cfg)
            if not cleaned_input.strip():
                theme.note(
                    "Nothing survived cleaning — every token was a stopword or "
                    "too short. Try a longer review.", "alert",
                )
            else:
                label, scores = ml.predict_one(result.pipeline, cleaned_input)
                theme.prediction_card(label, scores.get(label))
                if scores:
                    theme.probability_meters(scores)

    if text.strip() and show_inspection:
        st.divider()
        theme.section("Preprocessing & Feature Extraction")
        cleaned_input = prep.clean_text(text, clean_cfg)
        kept, dropped = prep.tokenize_preview(text, clean_cfg)

        col_a, col_b = st.columns(2, gap="large")
        with col_a:
            theme.eyebrow("Normalized text")
            theme.code_box(cleaned_input)
        with col_b:
            theme.eyebrow(f"Tokenized units — {len(kept)} kept, {len(dropped)} dropped")
            theme.token_chips(kept, dropped)
            if dropped:
                st.caption("Struck-through tokens were filtered as stopwords or too short.")

        theme.section("Lexicon baselines", "Untrained references, scored on the raw text.")
        v_label, v_score = ml.vader_sentiment(text)
        t_label, t_score = ml.textblob_sentiment(text)
        m1, m2, m3 = st.columns(3)
        m1.metric("VADER", v_label.capitalize(), f"{v_score:+.3f}")
        m2.metric("TextBlob", t_label.capitalize(), f"{t_score:+.3f}")
        m3.metric("Trained model", ml.predict_one(result.pipeline, cleaned_input)[0].capitalize()
                  if cleaned_input.strip() else "—")


# ==========================================================================
# Batch Processing
# ==========================================================================
with tab_batch:
    theme.section("Batch Processing", "Score a whole file of reviews at once.")
    batch_file = st.file_uploader("CSV file", type=["csv"], key="batch")

    if batch_file is None:
        theme.note(
            "Upload a CSV containing a column of review text. Every row is scored "
            "with the active model and with VADER, and the result can be downloaded.",
            "info",
        )
    else:
        batch = pd.read_csv(batch_file, on_bad_lines="skip", encoding_errors="replace")
        st.dataframe(batch.head(), width="stretch")
        bcol = st.selectbox("Column containing the review text", list(batch.columns))

        if st.button("Score all rows", type="primary"):
            out = batch.copy()
            texts = out[bcol].astype(str)
            cleaned_batch = prep.clean_series(texts, clean_cfg)
            out["predicted_sentiment"] = result.pipeline.predict(cleaned_batch)
            out["vader_sentiment"] = [ml.vader_sentiment(t)[0] for t in texts]

            counts = out["predicted_sentiment"].value_counts()
            theme.kpi_row(
                [("Rows scored", f"{len(out):,}", "")]
                + [(c.capitalize(), f"{counts.get(c, 0):,}",
                    f"{counts.get(c, 0) / len(out):.1%}")
                   for c in ("positive", "neutral", "negative") if c in counts.index],
                accent_first=True,
            )
            st.dataframe(out.head(100), width="stretch", height=360)
            st.download_button(
                "⬇  Download scored CSV",
                out.to_csv(index=False).encode("utf-8"),
                file_name="scored_reviews.csv", mime="text/csv",
            )


# ==========================================================================
# Model Evaluation
# ==========================================================================
with tab_eval:
    m = result.metrics
    tiles = [
        ("Accuracy", f"{m['accuracy']:.2%}", "overall correct"),
        ("Precision", f"{m['precision']:.2%}", "of predicted positives"),
        ("Recall", f"{m['recall']:.2%}", "of actual positives"),
        ("F1 score", f"{m['f1']:.2%}", "harmonic mean"),
    ]
    if "roc_auc" in m:
        tiles.append(("ROC AUC", f"{m['roc_auc']:.3f}", "ranking quality"))
    theme.kpi_row(tiles, accent_first=True)
    st.caption(
        f"{model_name} · trained on {result.n_train:,} reviews · tested on "
        f"{result.n_test:,} · {result.n_features:,} TF-IDF features"
    )

    e1, e2, e3, e4 = st.tabs(
        ["Confusion matrix", "Per-class report", "ROC curve", "Influential words"]
    )

    with e1:
        c_chart, c_txt = st.columns([3, 2], gap="large")
        with c_chart:
            normalise = st.checkbox("Show as row percentages", True)
            st.plotly_chart(
                viz.confusion_heatmap(result.confusion, result.labels, normalise),
                width="stretch",
            )
        with c_txt:
            st.markdown(
                "**Reading this grid.** Each row is a true class, each column the "
                "prediction. The diagonal is correct; everything off it is an error. "
                "A bright cell away from the diagonal marks two classes the model "
                "systematically confuses."
            )
            st.dataframe(
                pd.DataFrame(result.confusion,
                             index=[f"Actual {l}" for l in result.labels],
                             columns=[f"Pred. {l}" for l in result.labels]),
                width="stretch",
            )

    with e2:
        st.dataframe(result.report, width="stretch", height=300)
        st.caption(
            "`support` is the number of test reviews per class. With imbalanced "
            "data, trust the macro-average F1 over raw accuracy."
        )

    with e3:
        points = ml.roc_points(result)
        if points is None:
            theme.note(
                "The ROC curve is drawn for binary problems. Switch on "
                "<b>Drop neutral class</b> under <i>Data source & labelling</i>.",
                "info",
            )
        else:
            fpr, tpr = points
            st.plotly_chart(viz.roc_figure(fpr, tpr, m.get("roc_auc", 0.0)),
                            width="stretch")

    with e4:
        features = ml.top_features(result, 12)
        if features is None:
            theme.note(
                "The calibrated SVM does not expose per-word weights. Switch the "
                "active model to Logistic Regression or Naive Bayes to inspect them.",
                "info",
            )
        else:
            fcols = st.columns(min(len(result.labels), 3), gap="medium")
            for col, cls in zip(fcols, result.labels):
                with col:
                    st.plotly_chart(viz.feature_weight_bar(features, cls, 12),
                                    width="stretch")

    st.divider()
    import joblib

    buffer = io.BytesIO()
    joblib.dump(result.pipeline, buffer)
    st.download_button("⬇  Download trained model (.joblib)", buffer.getvalue(),
                       file_name="sentiment_model.joblib")


# ==========================================================================
# Dataset Explorer
# ==========================================================================
with tab_data:
    majority = balance.loc[balance["count"].idxmax()]
    theme.kpi_row(
        [
            ("Rows in file", f"{len(raw):,}", "products"),
            ("Reviews prepared", f"{len(work):,}", "after splitting"),
            ("Median length", f"{work['word_count'].median():.0f}", "words"),
            ("Majority class", majority["sentiment"].capitalize(),
             f"{majority['percent']:.1f}% of data"),
        ],
        accent_first=True,
    )

    if label_source == "lexicon":
        theme.note(
            "<b>Why labels come from VADER, not the star rating.</b> This dataset's "
            "<code>rating</code> column is each <i>product's average</i> rating (95% of "
            "products sit between 3.9 and 4.5) — not a per-review score. Deriving "
            "labels from it yields <b>31 negatives out of 15,284</b>, and every review "
            "of a product would inherit one identical label. Sentiment is therefore "
            "labelled per review with VADER, so the classifier is trained under "
            "<i>weak supervision</i>.",
            "warn",
        )

    d1, d2, d3, d4 = st.tabs(["Distribution", "Vocabulary", "Raw data", "Schema"])

    with d1:
        c1, c2 = st.columns([3, 2], gap="large")
        c1.plotly_chart(viz.class_distribution(balance), width="stretch")
        with c2:
            st.plotly_chart(viz.class_share_bar(balance), width="stretch")
            st.dataframe(
                balance.rename(columns={"sentiment": "Sentiment",
                                        "count": "Reviews", "percent": "%"}),
                width="stretch", hide_index=True,
            )

        imbalance = balance["count"].max() / max(balance["count"].min(), 1)
        if imbalance > 3:
            theme.note(
                f"<b>Class imbalance {imbalance:.1f} : 1.</b> Accuracy alone will "
                "mislead — read the per-class F1 scores under Model Evaluation.",
                "alert",
            )

        rating_fig = viz.rating_distribution(work)
        if rating_fig is not None:
            st.plotly_chart(rating_fig, width="stretch")

        measure = st.radio(
            "Measure", ["word_count", "char_count"], horizontal=True,
            format_func=lambda v: "Words" if v == "word_count" else "Characters",
        )
        l1, l2 = st.columns([3, 2], gap="large")
        l1.plotly_chart(viz.length_distribution(work, measure), width="stretch")
        l2.plotly_chart(viz.length_box(work, measure), width="stretch")

    with d2:
        gram = st.radio(
            "N-gram size", [1, 2, 3], horizontal=True,
            format_func=lambda n: {1: "Single words", 2: "Word pairs",
                                   3: "Word triples"}[n],
        )
        classes = list(balance["sentiment"])
        vtabs = st.tabs([c.capitalize() for c in classes] + ["All reviews"])
        for vtab, cls in zip(vtabs, classes):
            with vtab:
                subset = cleaned[work["sentiment"] == cls]
                a, b = st.columns([2, 3], gap="large")
                with a:
                    frame = cached_ngrams(subset, gram, 14)
                    if frame.empty:
                        st.info("Not enough text for this class.")
                    else:
                        st.plotly_chart(
                            viz.ngram_bar(frame, f"Most frequent — {cls}", cls),
                            width="stretch",
                        )
                with b:
                    png = cached_wordcloud(subset, cls)
                    if png is None:
                        st.info("Install `wordcloud` to see word clouds.")
                    else:
                        st.image(png, width="stretch")
        with vtabs[-1]:
            st.plotly_chart(
                viz.ngram_bar(cached_ngrams(cleaned, gram, 20),
                              "Most frequent — all reviews"),
                width="stretch",
            )

    with d3:
        st.dataframe(raw.head(100), width="stretch", height=400)
        show = ["text", "sentiment"] + [c for c in ("rating", "word_count")
                                        if c in work.columns]
        theme.section("Model-ready reviews")
        st.dataframe(work[show].head(200), width="stretch", height=360)
        st.download_button(
            "⬇  Download prepared dataset (CSV)",
            work.to_csv(index=False).encode("utf-8"),
            file_name="prepared_reviews.csv", mime="text/csv",
        )

    with d4:
        schema = pd.DataFrame({
            "column": raw.columns,
            "dtype": [str(raw[c].dtype) for c in raw.columns],
            "non-null": [int(raw[c].notna().sum()) for c in raw.columns],
            "missing": [int(raw[c].isna().sum()) for c in raw.columns],
            "unique": [int(raw[c].nunique(dropna=True)) for c in raw.columns],
        })
        schema["missing %"] = (schema["missing"] / len(raw) * 100).round(2)
        st.dataframe(schema, width="stretch", hide_index=True, height=420)
        st.json({"text column": text_col, "rating column": rating_col,
                 "label column": label_col, "label source": label_choice,
                 "split multi-review cells": split_reviews})


# ==========================================================================
# Documentation
# ==========================================================================
with tab_docs:
    st.markdown(
        f"""
### Objective
Classify the sentiment of Amazon product reviews and expose the whole workflow —
loading, exploration, cleaning, modelling and prediction — as a deployed Streamlit app.

### Dataset
| | |
|---|---|
| Source | Kaggle — Amazon product reviews (`{source_name}`) |
| Raw rows | {len(raw):,} products |
| Columns | {len(raw.columns)} |
| Reviews after preparation | **{len(work):,}** |
| Classes | {', '.join(balance['sentiment'])} |

### Two data problems, and how they were handled

**1. Reviews are packed many-to-a-cell.** Each product row stores roughly eight
reviews inside `review_content`, comma separated. One row per product gives only
{len(raw):,} documents — far too few to train on. The loader splits these cells into
individual reviews; because review text itself contains commas, fragments shorter
than the length threshold are discarded rather than trusted, yielding
**{len(work):,} coherent review snippets**.

**2. The `rating` column is not a per-review score.** It is the *product's average*
rating, 2.0–5.0, with ~95% of products between 3.9 and 4.5. The usual
"4 stars and up = positive, 2 and below = negative" rule produces **31 negatives out
of 15,284**, and every review of a product would inherit an identical label. Labels
are therefore generated **per review using the VADER lexicon**, and the supervised
model is trained under *weak supervision*.

### Pipeline
1. **Load & map** — schema auto-detection for the text and rating columns.
2. **Clean** — HTML and URL stripping, contraction expansion, lowercasing,
   punctuation and digit removal, stopword removal with a
   **{len(prep.KEEP_WORDS)}-word negation whitelist**.
3. **Vectorise** — TF-IDF, unigrams and bigrams, sublinear term frequency,
   {result.n_features:,} features.
4. **Classify** — Logistic Regression, Multinomial Naive Bayes, or a calibrated
   Linear SVM, on a stratified 80/20 split.
5. **Evaluate** — accuracy, precision, recall, F1, confusion matrix, ROC/AUC,
   and the most influential words per class.

### Negation handling
Standard English stopword lists contain `not`, `no`, `never` and `isn't`. Removing
them turns *“not good”* into *“good”* and flips the label. The cleaner whitelists
**{len(prep.KEEP_WORDS)} negation and intensifier words**:

```
"This product is not good at all, I would not recommend it."
  ->  "{prep.clean_text("This product is not good at all, I would not recommend it.", clean_cfg)}"
```

### Chart colour is a diverging scale, not red/green
Sentiment runs negative → neutral → positive, so it takes a **diverging** palette.
The obvious red/green choice fails colour-vision testing — green ↔ red measures
ΔE 4.1 for deuteranopia against an 8.0 threshold, leaving the two poles nearly
identical for roughly 8% of male readers. Dark mode was validated separately rather
than flipped from light: the first dark red tried collided with the neutral gray at
ΔE 3.9 under protanopia. The shipped scale is **blue `#4a90e8` ↔ gray `#8f8d86` ↔
red `#b83232`** — worst-pair CVD ΔE **13.1**, normal-vision ΔE 16.0, all ≥3:1
contrast on the dark surface. Every class is directly labelled, so colour never
carries meaning alone.

### Honest limitations
- **Weak supervision.** A high test score shows the model reproduces VADER's
  judgements consistently — not that it matches human opinion. A genuine accuracy
  figure needs a hand-labelled sample.
- **Fragment splitting is heuristic.** Comma-splitting occasionally cuts a sentence
  that legitimately contained a comma.
- **Domain-bound.** Electronics and home goods; accuracy drops elsewhere.
- **Bag of words.** TF-IDF ignores word order beyond bigrams, so sarcasm and
  long-range negation are missed.

### Reproducing
```bash
pip install -r requirements.txt
streamlit run app.py
```
"""
    )
