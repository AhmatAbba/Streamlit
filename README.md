# Sentiment Analysis on Amazon Product Reviews

A Streamlit application that takes a Kaggle Amazon reviews dataset through the full
sentiment-analysis workflow: loading, exploration, text cleaning, model training,
evaluation and live prediction.

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at <http://localhost:8501>.

## Dataset

**Amazon Sales Dataset** (Kaggle) — `amazon.csv`, 1,465 products × 16 columns,
containing product metadata, prices, ratings and customer reviews.

The app auto-detects the review and rating columns, so other Kaggle review datasets
(CSV, TSV, JSON, JSONL or zipped) can be dropped into the `data/` folder or uploaded
from the sidebar without code changes.

## Two things about this dataset worth knowing

**1. Reviews are packed many-to-a-cell.** Each product row holds roughly eight reviews
inside `review_content`, comma separated. Taken as-is that is only 1,465 documents. The
loader splits these into individual reviews; because review text itself contains commas,
fragments below the length threshold are dropped rather than trusted. Result:
**15,284 usable review snippets**.

**2. `rating` is a product average, not a per-review score.** It ranges 2.0–5.0 with
~95% of products between 3.9 and 4.5. Labelling by the usual "≥4 positive, ≤2 negative"
rule gives **31 negatives out of 15,284** — unusable for classification, and every review
of a product would inherit the same label.

Sentiment labels are therefore generated **per review with the VADER lexicon**
(60.5% positive / 24.0% neutral / 15.5% negative), and the classifier is trained under
*weak supervision*. You can switch to rating-derived labels in the sidebar to see the
imbalance for yourself.

## Pages

| Page | Contents |
|---|---|
| 1 · Dataset | Schema detection, missing-value table, preview, prepared-data export |
| 2 · Exploratory Analysis | Class balance, rating distribution, length profiles, n-grams, word clouds per class |
| 3 · Text Preprocessing | Configurable cleaning pipeline with before/after comparison |
| 4 · Model Training | TF-IDF + classifier, full metrics, confusion matrix, ROC, influential words |
| 5 · Live Prediction | Single-review and batch scoring, with VADER/TextBlob baselines |
| 6 · Project Report | Write-up of method, results and limitations |

## Results

Logistic Regression, TF-IDF unigrams + bigrams, 20,000 features, 80/20 stratified split:

| Setting | Accuracy | Macro/Binary F1 | ROC AUC |
|---|---|---|---|
| Binary (positive vs negative) | **86.96%** | 0.870 | **0.939** |
| 3-class (incl. neutral) | 82.89% | 0.762 | 0.938 |

Linear SVM scores slightly higher on the 3-class task (84.98%); Naive Bayes is weakest
(69.64%). 3-fold cross-validation on the binary task: 85.3% ± 0.2%.

## A note on negation

Standard English stopword lists contain `not`, `no`, `never` and `isn't`. Removing them
turns *"not good"* into *"good"* and flips the label. The cleaner whitelists 23 negation
and intensifier words so they survive stopword removal:

```
"This product is not good at all, I would not recommend it."
  ->  "not good not recommend"
```

## Chart colour is a diverging scale, not red/green

Sentiment runs negative → neutral → positive, so it takes a **diverging** palette.
The obvious red/green choice fails colour-vision testing badly:

| Palette | CVD ΔE (deuteranopia) | Verdict |
|---|---|---|
| green `#0ca30c` ↔ red `#d03b3b` | **4.1** | fails — poles nearly identical |
| green `#2E9E6B` ↔ red `#D64545` | **5.4** | fails |
| **blue `#2a78d6` ↔ gray `#898781` ↔ red `#d03b3b`** | **9.1** | **passes** |

The threshold is 8.0, and roughly 8% of men have red-green colour vision
deficiency — with a red/green chart they cannot tell positive from negative bars.
The app uses blue ↔ gray ↔ red, verified with a palette validator, and every class
is directly labelled so colour never carries meaning alone.

Other chart rules applied: thin marks with 4px rounded ends, 2px surface gaps
instead of borders, hairline solid gridlines, one axis per plot (never dual-axis),
single-hue sequential ramp for the confusion matrix, and a segmented share bar
rather than a donut.

## Project layout

```
.
├── app.py                 # Streamlit UI, six pages
├── amazon.csv             # Kaggle dataset
├── requirements.txt
├── .streamlit/config.toml # Theme and upload limits
├── data/                  # Drop additional datasets here
└── src/
    ├── data_loader.py     # Loading, schema detection, review splitting, labelling
    ├── preprocessing.py   # Cleaning pipeline, n-gram counting
    ├── model.py           # TF-IDF pipelines, metrics, VADER/TextBlob baselines
    ├── theme.py           # Design tokens, CSS, KPI tiles and verdict cards
    └── viz.py             # Plotly and word-cloud figures
```

## Limitations

- **Weak supervision** — a high score shows the model reproduces VADER's judgements
  consistently, not that it matches human opinion. A real accuracy figure needs a
  hand-labelled sample.
- **Heuristic splitting** — comma-splitting occasionally cuts a sentence that
  legitimately contained a comma.
- **Domain-bound** — electronics and home goods; accuracy drops elsewhere.
- **Bag of words** — TF-IDF ignores word order beyond bigrams, so sarcasm and
  long-range negation are missed.
