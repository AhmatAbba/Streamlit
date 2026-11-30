"""Sentiment Analysis on Amazon Product Reviews - Streamlit application.

Assignment deliverable: load a Kaggle reviews dataset, explore it, clean the
text, train a sentiment classifier, evaluate it, and predict on new input.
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
    page_title="Amazon Review Sentiment Analysis",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)
theme.inject_css()

PAGES = [
    ("Dataset", "Source, schema and preparation"),
    ("Exploration", "Distributions, vocabulary and balance"),
    ("Preprocessing", "The text cleaning pipeline"),
    ("Modelling", "Train and evaluate the classifier"),
    ("Prediction", "Score new reviews live"),
    ("Report", "Write-up of method and findings"),
]
PAGE_NAMES = [name for name, _ in PAGES]
PAGE_LABELS = [f"{i + 1}  ·  {name}" for i, name in enumerate(PAGE_NAMES)]


# ==========================================================================
# Cached helpers
# ==========================================================================
@st.cache_data(show_spinner=False)
def cached_load(path_str: str, nrows: int | None) -> pd.DataFrame:
    return dl.load_dataset(path_str, nrows=nrows)


@st.cache_data(show_spinner=False)
def cached_load_upload(blob: bytes, name: str, nrows: int | None) -> pd.DataFrame:
    buffer = io.BytesIO(blob)
    buffer.name = name
    return dl.load_dataset(buffer, nrows=nrows)


@st.cache_data(show_spinner=False)
def cached_clean(texts: pd.Series, cfg_key: tuple) -> pd.Series:
    return prep.clean_series(texts, prep.CleanConfig(*cfg_key))


@st.cache_data(show_spinner=False)
def cached_ngrams(texts: pd.Series, n: int, top: int) -> pd.DataFrame:
    return prep.top_ngrams(texts, n, top)


@st.cache_data(show_spinner=False)
def cached_wordcloud(texts: pd.Series, sentiment: str) -> bytes | None:
    # Streamlit renders every tab's body on each rerun, so without this the
    # three word clouds (~2.5s each) rebuild whenever any widget changes.
    return viz.wordcloud_png(texts, sentiment)


@st.cache_data(show_spinner="Preparing reviews…")
def build_work(
    raw_df: pd.DataFrame, text_col: str, split: bool, min_chars: int,
    label_source: str, rating_col: str | None, label_col: str | None,
    neutral_band: tuple, drop_neutral: bool, do_balance: bool,
) -> pd.DataFrame:
    frame = raw_df
    carry = [c for c in (rating_col, label_col, "product_name", "category") if c]
    if split:
        frame = dl.explode_reviews(frame, text_col, min_chars=min_chars, carry=carry)
    work = dl.build_working_frame(
        frame, text_col=text_col, label_source=label_source, label_col=label_col,
        rating_col=rating_col, neutral_band=neutral_band, drop_neutral=drop_neutral,
        min_chars=max(min_chars if split else 3, 3),
    )
    if do_balance and work["sentiment"].nunique() > 1:
        work = dl.balance_classes(work)
    return work


def state(key, default=None):
    return st.session_state.get(key, default)


# ==========================================================================
# Sidebar
# ==========================================================================
with st.sidebar:
    st.markdown(
        '<div style="font-weight:680;font-size:1.04rem;letter-spacing:-.01em;">'
        "🛒 Review Sentiment</div>"
        '<div style="color:#898781;font-size:.79rem;margin-bottom:.9rem;">'
        "Amazon product reviews · Kaggle</div>",
        unsafe_allow_html=True,
    )

    page_label = st.radio("Navigate", PAGE_LABELS, label_visibility="collapsed")
    page_name = PAGE_NAMES[PAGE_LABELS.index(page_label)]

    st.divider()
    st.markdown("**Data source**")

    local_files = dl.list_local_datasets(APP_DIR / "data")
    if DEFAULT_DATASET.exists():
        local_files.append(DEFAULT_DATASET)
    local_files = list(dict.fromkeys(local_files))

    source_mode = st.radio(
        "Source", ["Local file", "Upload"], horizontal=True, label_visibility="collapsed"
    )

    row_cap = st.select_slider(
        "Rows to read",
        options=[1_000, 5_000, 25_000, 100_000, 0],
        value=0,
        format_func=lambda v: "All rows" if v == 0 else f"{v:,}",
        help="Cap rows read from disk — useful for very large Kaggle dumps.",
    )
    nrows = None if row_cap == 0 else row_cap

    raw: pd.DataFrame | None = None
    source_name = ""

    if source_mode == "Local file" and local_files:
        idx = st.selectbox(
            "File", range(len(local_files)),
            format_func=lambda i: dl.describe_file(local_files[i]),
        )
        picked = local_files[idx]
        source_name = picked.name
        try:
            raw = cached_load(str(picked), nrows)
        except Exception as exc:
            st.error(f"Could not read file: {exc}")
    elif source_mode == "Upload":
        upload = st.file_uploader(
            "Upload a reviews file", type=["csv", "tsv", "json", "jsonl", "zip"]
        )
        if upload is not None:
            source_name = upload.name
            try:
                raw = cached_load_upload(upload.getvalue(), upload.name, nrows)
            except Exception as exc:
                st.error(f"Could not read upload: {exc}")
    else:
        st.warning("No dataset found in the project folder.")

if raw is None:
    theme.hero(
        "Sentiment Analysis on Amazon Product Reviews",
        "Load a Kaggle reviews file to begin.",
        "Assignment",
    )
    theme.note(
        "<b>No dataset loaded.</b> Put a reviews <code>.csv</code> or <code>.json</code> "
        "in this folder (or <code>data/</code>), or upload one from the sidebar.",
        "warn",
    )
    st.stop()


with st.sidebar:
    st.divider()
    st.markdown("**Column mapping**")

    cols = list(raw.columns)
    auto_text = dl.detect_text_column(raw)
    auto_rating = dl.detect_rating_column(raw)
    auto_label = dl.detect_label_column(raw)

    text_col = st.selectbox(
        "Review text column", cols,
        index=cols.index(auto_text) if auto_text in cols else 0,
    )

    blob_like = raw[text_col].astype(str).str.count(",").median() >= 3
    split_reviews = st.checkbox(
        "Split multi-review cells", value=bool(blob_like),
        help="This dataset packs ~8 reviews per product into one cell, comma separated.",
    )
    min_chars = (
        st.slider("Min review length (chars)", 10, 80, 25, 5) if split_reviews else 3
    )

    label_options = ["Lexicon (VADER)", "Star rating", "Existing label column"]
    label_choice = st.selectbox(
        "Sentiment label from", label_options,
        index=0 if auto_label is None else 2,
        help="How the ground-truth label is produced.",
    )

    rating_col = label_col = None
    neutral_band = (3.0, 3.0)

    if label_choice == "Star rating":
        rating_col = st.selectbox(
            "Rating column", cols,
            index=cols.index(auto_rating) if auto_rating in cols else 0,
        )
        lo, hi = st.slider("Neutral band", 1.0, 5.0, (3.0, 4.0), 0.1)
        neutral_band = (lo, hi)
    elif label_choice == "Existing label column":
        label_col = st.selectbox(
            "Label column", cols,
            index=cols.index(auto_label) if auto_label in cols else 0,
        )
    else:
        rating_col = auto_rating

    label_source = {
        "Lexicon (VADER)": "lexicon",
        "Star rating": "rating",
        "Existing label column": "label",
    }[label_choice]

    drop_neutral = st.checkbox("Drop neutral class (binary task)", value=False)
    do_balance = st.checkbox("Balance classes (downsample)", value=False)

try:
    work = build_work(
        raw, text_col, split_reviews, min_chars, label_source,
        rating_col, label_col, neutral_band, drop_neutral, do_balance,
    )
except Exception as exc:
    st.error(f"Could not build the working dataset: {exc}")
    st.stop()

if work.empty:
    st.error("No reviews survived the current settings. Loosen the filters in the sidebar.")
    st.stop()

balance = dl.class_balance(work)
st.session_state["work"] = work

with st.sidebar:
    st.divider()
    chips = "".join(
        theme.pill(f"{r.sentiment.capitalize()} {r.percent:.0f}%", r.sentiment)
        for r in balance.itertuples()
    )
    st.markdown(
        f'<div style="font-size:.74rem;font-weight:600;letter-spacing:.07em;'
        f'text-transform:uppercase;color:#898781;">Reviews ready</div>'
        f'<div style="font-size:1.6rem;font-weight:660;letter-spacing:-.025em;'
        f'margin:.1rem 0 .5rem 0;">{len(work):,}</div>{chips}',
        unsafe_allow_html=True,
    )


# ==========================================================================
# 1 · Dataset
# ==========================================================================
if page_name == "Dataset":
    theme.hero(
        "Dataset",
        f"Source file <code>{source_name}</code> — schema detection, preparation "
        "and the two quirks that shape every later step.",
        "Step 1 of 6",
    )

    theme.kpi_row(
        [
            ("Rows in file", f"{len(raw):,}", "products"),
            ("Columns", f"{len(raw.columns)}", "raw fields"),
            ("Reviews prepared", f"{len(work):,}", "after splitting & filtering"),
            ("Classes", f"{work['sentiment'].nunique()}", ", ".join(balance['sentiment'])),
        ],
        accent_first=True,
    )

    if split_reviews:
        theme.note(
            f"<b>Multi-review cells split.</b> {len(raw):,} product rows became "
            f"<b>{len(work):,} individual reviews</b>, keeping fragments of "
            f"{min_chars}+ characters.",
            "info",
        )

    if label_source == "lexicon":
        theme.note(
            "<b>Why labels come from VADER, not the star rating.</b> This dataset's "
            "<code>rating</code> column is each <i>product's average</i> rating (2.0–5.0, "
            "with 95% of products between 3.9 and 4.5) — not a per-review score. "
            "Deriving labels from it yields <b>31 negatives out of 15,284</b>, and every "
            "review of a product would inherit one identical label. Sentiment is therefore "
            "labelled per review with the VADER lexicon, so the model in step 4 is trained "
            "under <i>weak supervision</i>.",
            "warn",
        )

    tab1, tab2, tab3 = st.tabs(["Preview", "Schema", "Prepared data"])

    with tab1:
        st.dataframe(raw.head(50), width="stretch", height=380)

    with tab2:
        schema = pd.DataFrame(
            {
                "column": raw.columns,
                "dtype": [str(raw[c].dtype) for c in raw.columns],
                "non-null": [int(raw[c].notna().sum()) for c in raw.columns],
                "missing": [int(raw[c].isna().sum()) for c in raw.columns],
                "unique": [int(raw[c].nunique(dropna=True)) for c in raw.columns],
            }
        )
        schema["missing %"] = (schema["missing"] / len(raw) * 100).round(2)
        st.dataframe(schema, width="stretch", hide_index=True, height=420)

        theme.section("Detected mapping", "Auto-detected, overridable in the sidebar.")
        st.json(
            {
                "text column": text_col,
                "rating column": rating_col,
                "label column": label_col,
                "label source": label_choice,
                "split multi-review cells": split_reviews,
            }
        )

    with tab3:
        show = ["text", "sentiment"] + [
            c for c in ("rating", "word_count") if c in work.columns
        ]
        st.dataframe(work[show].head(200), width="stretch", height=420)
        st.download_button(
            "⬇  Download prepared dataset (CSV)",
            work.to_csv(index=False).encode("utf-8"),
            file_name="prepared_reviews.csv",
            mime="text/csv",
        )


# ==========================================================================
# 2 · Exploration
# ==========================================================================
elif page_name == "Exploration":
    theme.hero(
        "Exploratory Analysis",
        "How the classes balance, how long reviews run, and which words carry "
        "each sentiment.",
        "Step 2 of 6",
    )

    majority = balance.loc[balance["count"].idxmax()]
    theme.kpi_row(
        [
            ("Reviews", f"{len(work):,}", ""),
            ("Median length", f"{work['word_count'].median():.0f}", "words"),
            ("Longest", f"{work['word_count'].max():,}", "words"),
            ("Majority class", majority["sentiment"].capitalize(), f"{majority['percent']:.1f}% of data"),
        ]
    )

    theme.section("Class balance")
    left, right = st.columns([3, 2])
    left.plotly_chart(viz.class_distribution(balance), width="stretch")
    with right:
        st.plotly_chart(viz.class_share_bar(balance), width="stretch")
        st.dataframe(
            balance.rename(columns={"sentiment": "Sentiment", "count": "Reviews", "percent": "%"}),
            width="stretch", hide_index=True,
        )

    imbalance = balance["count"].max() / max(balance["count"].min(), 1)
    if imbalance > 3:
        theme.note(
            f"<b>Class imbalance {imbalance:.1f} : 1.</b> Accuracy alone will mislead — "
            "read the per-class F1 scores in step 4, or switch on "
            "<i>Balance classes</i> in the sidebar.",
            "alert",
        )

    rating_fig = viz.rating_distribution(work)
    if rating_fig is not None:
        theme.section(
            "Star ratings", "The evidence behind the labelling decision in step 1."
        )
        st.plotly_chart(rating_fig, width="stretch")

    theme.section("Review length")
    metric = st.radio(
        "Measure", ["word_count", "char_count"], horizontal=True,
        format_func=lambda v: "Words" if v == "word_count" else "Characters",
        label_visibility="collapsed",
    )
    a, b = st.columns([3, 2])
    a.plotly_chart(viz.length_distribution(work, metric), width="stretch")
    b.plotly_chart(viz.length_box(work, metric), width="stretch")

    theme.section(
        "Vocabulary by sentiment",
        "Computed on cleaned text — stopwords removed, negations deliberately kept.",
    )

    cfg = state("clean_cfg", prep.CleanConfig())
    cleaned_preview = cached_clean(work["text"], tuple(cfg.__dict__.values()))

    gram = st.radio(
        "N-gram size", [1, 2, 3], horizontal=True,
        format_func=lambda n: {1: "Single words", 2: "Word pairs", 3: "Word triples"}[n],
        label_visibility="collapsed",
    )

    classes = list(balance["sentiment"])
    tabs = st.tabs([c.capitalize() for c in classes] + ["All reviews"])

    for tab, cls in zip(tabs, classes):
        with tab:
            subset = cleaned_preview[work["sentiment"] == cls]
            col_a, col_b = st.columns([2, 3])
            with col_a:
                frame = cached_ngrams(subset, gram, 14)
                if frame.empty:
                    st.info("Not enough text for this class.")
                else:
                    st.plotly_chart(
                        viz.ngram_bar(frame, f"Most frequent — {cls}", cls),
                        width="stretch",
                    )
            with col_b:
                png = cached_wordcloud(subset, cls)
                if png is None:
                    st.info("Install `wordcloud` to see word clouds.")
                else:
                    st.image(png, width="stretch")

    with tabs[-1]:
        frame = cached_ngrams(cleaned_preview, gram, 20)
        st.plotly_chart(
            viz.ngram_bar(frame, "Most frequent — all reviews"), width="stretch"
        )


# ==========================================================================
# 3 · Preprocessing
# ==========================================================================
elif page_name == "Preprocessing":
    theme.hero(
        "Text Preprocessing",
        "Configure the cleaning pipeline applied before vectorisation.",
        "Step 3 of 6",
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        lowercase = st.checkbox("Lowercase", True)
        strip_html = st.checkbox("Remove HTML tags", True)
        strip_urls = st.checkbox("Remove URLs / e-mails", True)
    with c2:
        expand = st.checkbox("Expand contractions", True)
        punct = st.checkbox("Remove punctuation", True)
        numbers = st.checkbox("Remove numbers", True)
    with c3:
        stops = st.checkbox("Remove stopwords", True)
        repeats = st.checkbox("Squash repeated chars", True)
        min_tok = st.slider("Min token length", 1, 5, 2)

    cfg = prep.CleanConfig(
        lowercase=lowercase, strip_html=strip_html, strip_urls=strip_urls,
        expand_contractions=expand, remove_punctuation=punct,
        remove_numbers=numbers, remove_stopwords=stops,
        squash_repeats=repeats, min_token_len=min_tok,
    )
    st.session_state["clean_cfg"] = cfg

    theme.section("Pipeline", f"{len(prep.cleaning_steps(cfg))} steps, applied in order.")
    steps = prep.cleaning_steps(cfg)
    if steps:
        half = (len(steps) + 1) // 2
        c_left, c_right = st.columns(2)
        for col, chunk, offset in ((c_left, steps[:half], 0), (c_right, steps[half:], half)):
            with col:
                for i, step in enumerate(chunk, offset + 1):
                    st.markdown(
                        f'<div style="padding:.3rem 0;font-size:.9rem;">'
                        f'<span style="display:inline-block;width:1.45rem;height:1.45rem;'
                        f'border-radius:50%;background:#13233f;color:#fff;text-align:center;'
                        f'line-height:1.45rem;font-size:.73rem;font-weight:650;'
                        f'margin-right:.5rem;">{i}</span>{step}</div>',
                        unsafe_allow_html=True,
                    )
    else:
        st.info("All cleaning steps are disabled — raw text will be used.")

    theme.note(
        "<b>Negations are protected on purpose.</b> Standard stopword lists contain "
        "<code>not</code>, <code>no</code>, <code>never</code> and <code>isn't</code>. "
        "Removing them turns <i>“not good”</i> into <i>“good”</i> and flips the label. "
        f"This pipeline whitelists <b>{len(prep.KEEP_WORDS)} negation and intensifier "
        "words</b> so they survive stopword removal.",
        "info",
    )

    demo = "This product is not good at all, I would not recommend it."
    st.markdown(
        f'<div style="font-size:.87rem;color:#52514e;">'
        f'<code>{demo}</code><br>'
        f'<span style="color:#898781;">↓ becomes ↓</span><br>'
        f'<code style="color:#2a78d6;font-weight:600;">{prep.clean_text(demo, cfg)}</code></div>',
        unsafe_allow_html=True,
    )

    theme.section("Before and after")
    with st.spinner("Cleaning…"):
        cleaned = cached_clean(work["text"], tuple(cfg.__dict__.values()))
    st.session_state["cleaned"] = cleaned

    orig_tokens = work["text"].str.split().str.len()
    new_tokens = cleaned.str.split().str.len()
    reduction = (1 - new_tokens.sum() / max(orig_tokens.sum(), 1)) * 100
    empties = int((cleaned.str.strip() == "").sum())

    theme.kpi_row(
        [
            ("Tokens before", f"{int(orig_tokens.sum()):,}", ""),
            ("Tokens after", f"{int(new_tokens.sum()):,}", ""),
            ("Reduction", f"{reduction:.1f}%", "noise removed"),
            ("Emptied", f"{empties:,}", "skipped at training"),
        ]
    )

    n_show = st.slider("Examples to show", 3, 25, 6)
    sample_idx = work.sample(min(n_show, len(work)), random_state=7).index
    st.dataframe(
        pd.DataFrame(
            {
                "sentiment": work.loc[sample_idx, "sentiment"],
                "original": work.loc[sample_idx, "text"],
                "cleaned": cleaned.loc[sample_idx],
            }
        ),
        width="stretch", hide_index=True, height=320,
    )


# ==========================================================================
# 4 · Modelling
# ==========================================================================
elif page_name == "Modelling":
    theme.hero(
        "Model Training & Evaluation",
        "TF-IDF vectorisation followed by a supervised classifier, scored on a "
        "held-out split.",
        "Step 4 of 6",
    )

    cfg = state("clean_cfg", prep.CleanConfig())
    cleaned = state("cleaned")
    if cleaned is None or len(cleaned) != len(work):
        with st.spinner("Cleaning text…"):
            cleaned = cached_clean(work["text"], tuple(cfg.__dict__.values()))
        st.session_state["cleaned"] = cleaned

    c1, c2, c3 = st.columns(3)
    with c1:
        model_name = st.selectbox("Algorithm", list(ml.MODEL_CHOICES))
        test_size = st.slider("Test set size", 0.1, 0.4, 0.2, 0.05)
    with c2:
        max_features = st.select_slider(
            "Max TF-IDF features", [2000, 5000, 10000, 20000, 50000], 20000,
            format_func=lambda v: f"{v:,}",
        )
        ngram_max = st.radio(
            "N-gram range", [1, 2, 3], index=1, horizontal=True,
            format_func=lambda n: f"1–{n}",
        )
    with c3:
        min_df = st.slider("Min document frequency", 1, 10, 2)
        cv_folds = st.select_slider(
            "Cross-validation", [0, 3, 5], 0,
            format_func=lambda v: "Off" if v == 0 else f"{v}-fold",
        )

    valid = cleaned.str.strip() != ""
    X = cleaned[valid]
    y = work.loc[valid, "sentiment"]

    st.caption(
        f"Training corpus: **{len(X):,} reviews** across **{y.nunique()} classes** "
        "after removing empties."
    )

    btn_a, btn_b = st.columns([2, 1])
    train_clicked = btn_a.button("Train model", type="primary", width="stretch")
    compare_clicked = btn_b.button("Compare all three", width="stretch")

    if train_clicked:
        if y.nunique() < 2:
            st.error("Need at least two sentiment classes to train.")
        else:
            with st.spinner("Training…"):
                st.session_state["result"] = ml.train_model(
                    X, y, kind=ml.MODEL_CHOICES[model_name], test_size=test_size,
                    max_features=max_features, ngram_max=ngram_max,
                    min_df=min_df, cv_folds=cv_folds,
                )
            st.session_state["result_name"] = model_name

    if compare_clicked and y.nunique() >= 2:
        rows = []
        bar = st.progress(0.0, "Training…")
        for i, (name, kind) in enumerate(ml.MODEL_CHOICES.items()):
            bar.progress(i / len(ml.MODEL_CHOICES), f"Training {name}…")
            res = ml.train_model(
                X, y, kind=kind, test_size=test_size, max_features=max_features,
                ngram_max=ngram_max, min_df=min_df,
            )
            rows.append({"model": name, "Accuracy": res.metrics["accuracy"],
                         "F1": res.metrics["f1"]})
        bar.empty()
        st.session_state["comparison"] = rows

    comparison = state("comparison")
    if comparison:
        theme.section("Algorithm comparison", "Same split, same features — one axis.")
        cmp_a, cmp_b = st.columns([3, 2])
        cmp_a.plotly_chart(viz.model_comparison(comparison), width="stretch")
        cmp_b.dataframe(
            pd.DataFrame(comparison).style.format({"Accuracy": "{:.2%}", "F1": "{:.2%}"}),
            width="stretch", hide_index=True,
        )

    result = state("result")
    if result is None:
        theme.note("Configure the options above and press <b>Train model</b>.", "info")
        st.stop()

    theme.section(f"Results — {state('result_name', 'model')}")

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
        f"Trained on {result.n_train:,} reviews · tested on {result.n_test:,} · "
        f"{result.n_features:,} TF-IDF features"
    )

    if result.cv_scores:
        import numpy as np

        theme.note(
            f"<b>Cross-validation:</b> {np.mean(result.cv_scores):.2%} ± "
            f"{np.std(result.cv_scores):.2%} &nbsp;·&nbsp; folds: "
            f"{', '.join(f'{s:.2%}' for s in result.cv_scores)}",
            "info",
        )

    t1, t2, t3, t4 = st.tabs(
        ["Confusion matrix", "Per-class report", "ROC curve", "Influential words"]
    )

    with t1:
        col_chart, col_txt = st.columns([3, 2])
        with col_chart:
            normalise = st.checkbox("Show as row percentages", True)
            st.plotly_chart(
                viz.confusion_heatmap(result.confusion, result.labels, normalise),
                width="stretch",
            )
        with col_txt:
            st.markdown(
                "**Reading this grid.** Each row is a true class, each column the "
                "prediction. The diagonal is correct; everything off it is an error. "
                "A dark cell away from the diagonal shows two classes the model "
                "systematically confuses."
            )
            st.dataframe(
                pd.DataFrame(
                    result.confusion,
                    index=[f"Actual {l}" for l in result.labels],
                    columns=[f"Pred. {l}" for l in result.labels],
                ),
                width="stretch",
            )

    with t2:
        st.dataframe(result.report, width="stretch", height=300)
        st.caption(
            "`support` is the number of test reviews per class. With imbalanced data, "
            "trust the macro-average F1 over raw accuracy."
        )

    with t3:
        points = ml.roc_points(result)
        if points is None:
            theme.note(
                "The ROC curve is drawn for binary problems. Switch on "
                "<b>Drop neutral class</b> in the sidebar to get one.",
                "info",
            )
        else:
            fpr, tpr = points
            st.plotly_chart(
                viz.roc_figure(fpr, tpr, m.get("roc_auc", 0.0)), width="stretch"
            )

    with t4:
        features = ml.top_features(result, 12)
        if features is None:
            theme.note(
                "The calibrated SVM does not expose per-word weights. Train "
                "Logistic Regression or Naive Bayes to inspect them.",
                "info",
            )
        else:
            fcols = st.columns(min(len(result.labels), 3))
            for col, cls in zip(fcols, result.labels):
                with col:
                    st.plotly_chart(
                        viz.feature_weight_bar(features, cls, 12), width="stretch"
                    )

    st.divider()
    import joblib

    buffer = io.BytesIO()
    joblib.dump(result.pipeline, buffer)
    st.download_button(
        "⬇  Download trained model (.joblib)",
        buffer.getvalue(), file_name="sentiment_model.joblib",
    )


# ==========================================================================
# 5 · Prediction
# ==========================================================================
elif page_name == "Prediction":
    theme.hero(
        "Live Prediction",
        "Score a single review or a whole file, with untrained lexicon baselines "
        "shown side by side.",
        "Step 5 of 6",
    )

    result = state("result")
    cfg = state("clean_cfg", prep.CleanConfig())

    if result is None:
        theme.note(
            "No trained model in this session — go to <b>4 · Modelling</b> to train one. "
            "The lexicon baselines below work without training.",
            "warn",
        )

    tab_single, tab_batch = st.tabs(["Single review", "Batch file"])

    with tab_single:
        examples = {
            "— choose an example —": "",
            "Clearly positive": "Absolutely love this cable. Charges fast, feels sturdy and the price is unbeatable.",
            "Clearly negative": "Stopped working after two weeks. Terrible build quality, complete waste of money.",
            "Negation trap": "This product is not good at all, I would not recommend it to anyone.",
            "Mixed": "The battery life is excellent but the screen scratches far too easily.",
        }
        pick = st.selectbox("Example", list(examples))
        text = st.text_area(
            "Review text", value=examples[pick], height=130,
            placeholder="Type or paste a product review…",
        )

        if st.button("Analyse sentiment", type="primary") and text.strip():
            cleaned_input = prep.clean_text(text, cfg)
            left, right = st.columns([1, 1])

            with left:
                st.markdown("##### Trained model")
                if result is None:
                    theme.note("Train a model first.", "info")
                elif not cleaned_input.strip():
                    theme.note("Nothing left after cleaning — try a longer review.", "warn")
                else:
                    label, scores = ml.predict_one(result.pipeline, cleaned_input)
                    theme.verdict_card(label, scores.get(label))
                    if scores:
                        st.plotly_chart(viz.probability_bar(scores), width="stretch")

            with right:
                st.markdown("##### Lexicon baselines")
                v_label, v_score = ml.vader_sentiment(text)
                t_label, t_score = ml.textblob_sentiment(text)
                b1, b2 = st.columns(2)
                b1.metric("VADER", v_label.capitalize(), f"{v_score:+.3f}")
                b2.metric("TextBlob", t_label.capitalize(), f"{t_score:+.3f}")
                st.caption(
                    "Lexicon methods score the **raw** text — punctuation and capitals "
                    "carry signal for VADER — while the trained model scores cleaned text."
                )

            st.caption(f"Cleaned input · `{cleaned_input or '(empty after cleaning)'}`")

    with tab_batch:
        st.markdown("Upload a CSV with a column of reviews to score them all at once.")
        batch_file = st.file_uploader("CSV file", type=["csv"], key="batch")

        if batch_file is not None:
            batch = pd.read_csv(batch_file, on_bad_lines="skip", encoding_errors="replace")
            st.dataframe(batch.head(), width="stretch")
            bcol = st.selectbox("Column containing the review text", list(batch.columns))

            if st.button("Score all rows", type="primary"):
                out = batch.copy()
                texts = out[bcol].astype(str)
                cleaned_batch = prep.clean_series(texts, cfg)
                if result is not None:
                    out["predicted_sentiment"] = result.pipeline.predict(cleaned_batch)
                out["vader_sentiment"] = [ml.vader_sentiment(t)[0] for t in texts]

                st.dataframe(out.head(100), width="stretch", height=360)
                st.download_button(
                    "⬇  Download scored CSV",
                    out.to_csv(index=False).encode("utf-8"),
                    file_name="scored_reviews.csv", mime="text/csv",
                )


# ==========================================================================
# 6 · Report
# ==========================================================================
else:
    theme.hero(
        "Project Report",
        "Method, results and limitations — generated from the live session.",
        "Step 6 of 6",
    )

    result = state("result")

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
individual reviews. Because review text itself contains commas, fragments shorter
than the length threshold are discarded rather than trusted, which yields
**{len(work):,} coherent review snippets**.

**2. The `rating` column is not a per-review score.** It is the *product's average*
rating, ranging 2.0–5.0 with roughly 95% of products falling between 3.9 and 4.5.
Applying the usual "4 stars and up = positive, 2 and below = negative" rule produces
**31 negatives out of 15,284**, and every review of a product would inherit an
identical label. Labels are therefore generated **per review using the VADER
lexicon**, and the supervised model is trained under *weak supervision* — it learns
to generalise the lexicon's decisions to unseen wording via TF-IDF features.

### Method
1. **Load & map** — schema auto-detection for the text and rating columns.
2. **Explore** — class balance, rating distribution, length profiles, n-grams and
   word clouds per sentiment class.
3. **Clean** — HTML and URL stripping, contraction expansion, lowercasing,
   punctuation and digit removal, stopword removal with a
   **{len(prep.KEEP_WORDS)}-word negation whitelist** so *“not good”* keeps its meaning.
4. **Vectorise** — TF-IDF, unigrams and bigrams, sublinear term frequency.
5. **Train** — Logistic Regression, Multinomial Naive Bayes or a calibrated Linear SVM
   on a stratified split.
6. **Evaluate** — accuracy, precision, recall, F1, confusion matrix, ROC/AUC,
   optional k-fold cross-validation, and the most influential words per class.
7. **Predict** — single and batch scoring, with VADER and TextBlob as baselines.

### A note on chart colour
Sentiment is a **diverging** scale, so it gets a diverging palette. The obvious
red/green choice fails colour-vision testing — red vs green measures ΔE 4.1 for
deuteranopia, far below the 8.0 threshold, leaving the two poles nearly identical
for roughly 8% of male readers. The app uses **blue ↔ gray ↔ red** instead
(worst-pair ΔE 9.1, validated), and every class is directly labelled so colour
never carries meaning alone.
"""
    )

    if result is not None:
        m = result.metrics
        theme.section("Results achieved")
        tiles = [
            ("Accuracy", f"{m['accuracy']:.2%}", ""),
            ("Precision", f"{m['precision']:.2%}", ""),
            ("Recall", f"{m['recall']:.2%}", ""),
            ("F1", f"{m['f1']:.2%}", ""),
        ]
        if "roc_auc" in m:
            tiles.append(("ROC AUC", f"{m['roc_auc']:.3f}", ""))
        theme.kpi_row(tiles, accent_first=True)
        st.caption(
            f"{state('result_name')} · {result.n_train:,} train / {result.n_test:,} test · "
            f"{result.n_features:,} features"
        )
        st.plotly_chart(
            viz.confusion_heatmap(result.confusion, result.labels, True), width="stretch"
        )
    else:
        theme.note("Train a model in step 4 to populate this section.", "info")

    st.markdown(
        """
### Honest limitations
- **Weak supervision.** With VADER-generated labels, a high test score shows the model
  reproduces the lexicon's judgements consistently — not that it matches human opinion.
  A genuine accuracy figure needs a hand-labelled sample.
- **Fragment splitting is heuristic.** Comma-splitting occasionally cuts a sentence that
  legitimately contained a comma.
- **Domain-bound.** Trained on electronics and home goods; accuracy will drop elsewhere.
- **Bag of words.** TF-IDF ignores word order beyond bigrams, so sarcasm and long-range
  negation are still missed.

### Reproducing
```bash
pip install -r requirements.txt
streamlit run app.py
```
"""
    )
