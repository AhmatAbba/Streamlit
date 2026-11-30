"""Plotly and word-cloud figures.

Chart rules applied throughout (see src/theme.py for the palette rationale):
  * Sentiment is a DIVERGING scale - blue (positive) <-> gray <-> red (negative).
    Validated at CVD ΔE 9.1; the conventional red/green pair measures 4.1 and is
    unusable for colourblind readers.
  * Thin marks, 4px rounded data-ends, 2px gaps between adjacent fills.
  * Hairline recessive gridlines; no dashes; one axis per plot.
  * Direct labels only where they fit - dense charts use the axis plus hover.
  * Magnitude grids use a single-hue sequential ramp, never a rainbow.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .theme import (
    AXIS,
    GRID,
    INK_MUTED,
    INK_PRIMARY,
    INK_SECONDARY,
    SENTIMENT_COLORS,
    SEQUENTIAL_DARK,
    SURFACE,
    FONT,
)

SENTIMENT_ORDER = ["negative", "neutral", "positive"]
ONE_HUE = "#4a90e8"  # sequential / single-series default (dark surface)


def _base(
    fig: go.Figure,
    title: str | None = None,
    height: int | None = None,
    xgrid: bool = False,
    ygrid: bool = True,
) -> go.Figure:
    """Apply shared chrome.

    Grid visibility is a parameter rather than something callers patch
    afterwards - this function sets axis defaults, so anything it applied
    unconditionally would silently override a caller's own update_*axes call.
    """
    fig.update_layout(
        margin=dict(l=14, r=16, t=52 if title else 14, b=14),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=13, color=INK_SECONDARY),
        title=dict(
            text=title or "",
            font=dict(size=14.5, color=INK_PRIMARY, weight=600),
            x=0, xanchor="left", y=0.97,
        ),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1,
            title="", font=dict(size=12), bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(font_family=FONT, font_size=12.5, bordercolor=AXIS,
                        bgcolor=SURFACE, font_color=INK_PRIMARY),
    )
    if height:
        fig.update_layout(height=height)
    # automargin lets the plot shrink to fit tick labels and titles, so an axis
    # band is never clipped by the container (a common dashboard failure).
    fig.update_xaxes(
        showgrid=xgrid, gridcolor=GRID, gridwidth=1, zeroline=False,
        linecolor=AXIS, linewidth=1,
        ticks="outside", tickcolor=AXIS, ticklen=4, automargin=True,
        tickfont=dict(size=12, color=INK_MUTED),
        title_font=dict(size=12, color=INK_MUTED),
    )
    fig.update_yaxes(
        showgrid=ygrid, gridcolor=GRID, gridwidth=1, zeroline=False,
        showline=False, automargin=True,
        tickfont=dict(size=12, color=INK_MUTED),
        title_font=dict(size=12, color=INK_MUTED),
    )
    return fig


def _order(frame: pd.DataFrame, col: str = "sentiment") -> pd.DataFrame:
    rank = {name: i for i, name in enumerate(SENTIMENT_ORDER)}
    out = frame.copy()
    out["_r"] = out[col].map(lambda s: rank.get(s, 99))
    return out.sort_values("_r").drop(columns="_r")


# --------------------------------------------------------------------------
# Class balance
# --------------------------------------------------------------------------
def class_distribution(balance: pd.DataFrame) -> go.Figure:
    """Magnitude per class. Three bars, each named on the axis - no legend needed."""
    frame = _order(balance)
    fig = go.Figure(
        go.Bar(
            x=frame["sentiment"].str.capitalize(),
            y=frame["count"],
            marker=dict(
                color=[SENTIMENT_COLORS[s] for s in frame["sentiment"]],
                cornerradius=4,
            ),
            text=[f"{c:,}" for c in frame["count"]],
            textposition="outside",
            textfont=dict(size=12.5, color=INK_SECONDARY),
            hovertemplate="<b>%{x}</b><br>%{y:,} reviews<extra></extra>",
            width=0.56,
        )
    )
    fig.update_layout(showlegend=False, bargap=0.3)
    # Headroom so the outside value labels are never clipped by the plot edge.
    fig.update_yaxes(title="Reviews", range=[0, frame["count"].max() * 1.16])
    fig.update_xaxes(title="")
    return _base(fig, "Reviews per sentiment class", 360)


def class_share_bar(balance: pd.DataFrame) -> go.Figure:
    """One whole split into three parts, read at a glance.

    A thin segmented bar rather than a donut - segments on a common baseline
    compare far more accurately than arcs, and the share is printed on each
    block that has room for it.
    """
    frame = _order(balance)
    total = frame["count"].sum()
    fig = go.Figure()

    for _, row in frame.iterrows():
        share = row["count"] / total * 100
        label = f"{share:.1f}%" if share >= 7 else ""
        fig.add_trace(
            go.Bar(
                x=[row["count"]],
                y=["share"],
                orientation="h",
                name=row["sentiment"].capitalize(),
                marker=dict(color=SENTIMENT_COLORS[row["sentiment"]], cornerradius=3),
                text=label,
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="#ffffff", size=13, weight=600),
                hovertemplate=f"<b>{row['sentiment'].capitalize()}</b><br>"
                              f"{row['count']:,} reviews ({share:.1f}%)<extra></extra>",
            )
        )

    fig.update_layout(
        barmode="stack",
        bargap=0.0,
        height=150,
        showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-0.25, x=0, xanchor="left"),
    )
    # 2px surface gap between segments rather than borders around them.
    fig.update_traces(marker_line_color=SURFACE, marker_line_width=2)
    fig = _base(fig, "Share of each class", 170, ygrid=False)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def rating_distribution(work: pd.DataFrame) -> go.Figure | None:
    if "rating" not in work.columns or work["rating"].isna().all():
        return None
    counts = work["rating"].round(1).value_counts().sort_index().reset_index()
    counts.columns = ["rating", "count"]
    fig = go.Figure(
        go.Bar(
            x=counts["rating"], y=counts["count"],
            marker=dict(color=ONE_HUE, cornerradius=3),
            hovertemplate="Rating %{x}<br>%{y:,} reviews<extra></extra>",
        )
    )
    fig.update_layout(showlegend=False, bargap=0.25)
    fig.update_xaxes(title="Product star rating")
    fig.update_yaxes(title="Reviews", rangemode="tozero")
    return _base(fig, "Star ratings cluster tightly around 4.0", 330)


# --------------------------------------------------------------------------
# Length
# --------------------------------------------------------------------------
def length_distribution(work: pd.DataFrame, column: str = "word_count") -> go.Figure:
    upper = work[column].quantile(0.99)
    capped = work[work[column] <= upper]
    label = "Words per review" if column == "word_count" else "Characters per review"

    fig = go.Figure()
    for sentiment in SENTIMENT_ORDER:
        subset = capped[capped["sentiment"] == sentiment]
        if subset.empty:
            continue
        fig.add_trace(
            go.Histogram(
                x=subset[column],
                name=sentiment.capitalize(),
                marker=dict(color=SENTIMENT_COLORS[sentiment], line=dict(width=0)),
                opacity=0.62,
                nbinsx=55,
                hovertemplate="%{x} · %{y:,}<extra></extra>",
            )
        )
    fig.update_layout(barmode="overlay", bargap=0.04)
    fig.update_xaxes(title=label)
    fig.update_yaxes(title="Reviews")
    return _base(fig, f"{label} (99th percentile cap)", 360)


def length_box(work: pd.DataFrame, column: str = "word_count") -> go.Figure:
    upper = work[column].quantile(0.99)
    capped = work[work[column] <= upper]
    fig = go.Figure()
    for sentiment in SENTIMENT_ORDER:
        subset = capped[capped["sentiment"] == sentiment]
        if subset.empty:
            continue
        fig.add_trace(
            go.Box(
                y=subset[column],
                name=sentiment.capitalize(),
                marker_color=SENTIMENT_COLORS[sentiment],
                boxpoints=False, line=dict(width=1.6), fillcolor="rgba(0,0,0,0)",
                hovertemplate="%{y}<extra></extra>",
            )
        )
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title="Words" if column == "word_count" else "Characters")
    return _base(fig, "Length by sentiment", 360)


# --------------------------------------------------------------------------
# N-grams
# --------------------------------------------------------------------------
def ngram_bar(frame: pd.DataFrame, title: str, sentiment: str | None = None) -> go.Figure:
    """Ranked horizontal bars, one hue. The axis carries the values."""
    colour = SENTIMENT_COLORS.get(sentiment or "", ONE_HUE)
    frame = frame.sort_values("count")
    fig = go.Figure(
        go.Bar(
            x=frame["count"], y=frame["ngram"], orientation="h",
            marker=dict(color=colour, cornerradius=3),
            hovertemplate="<b>%{y}</b><br>%{x:,} occurrences<extra></extra>",
        )
    )
    fig.update_layout(showlegend=False, bargap=0.32)
    fig.update_xaxes(title="Frequency")
    fig.update_yaxes(title="")
    return _base(fig, title, max(300, 26 * len(frame) + 80), xgrid=True, ygrid=False)


# --------------------------------------------------------------------------
# Model evaluation
# --------------------------------------------------------------------------
def confusion_heatmap(matrix: np.ndarray, labels: list[str], normalise: bool = False) -> go.Figure:
    """A magnitude grid - single-hue sequential ramp."""
    data = matrix.astype(float)
    if normalise:
        sums = data.sum(axis=1, keepdims=True)
        sums[sums == 0] = 1
        data = data / sums
        text = [[f"{v:.1%}" for v in row] for row in data]
        hover = "Actual %{y}<br>Predicted %{x}<br>%{z:.1%} of class<extra></extra>"
    else:
        text = [[f"{int(v):,}" for v in row] for row in data]
        hover = "Actual %{y}<br>Predicted %{x}<br>%{z:,.0f} reviews<extra></extra>"

    fig = go.Figure(
        go.Heatmap(
            z=data,
            x=[l.capitalize() for l in labels],
            y=[l.capitalize() for l in labels],
            text=text, texttemplate="%{text}",
            textfont=dict(size=13.5),
            colorscale=SEQUENTIAL_DARK, showscale=False,
            xgap=2, ygap=2,
            hovertemplate=hover,
        )
    )
    fig = _base(fig, "Confusion matrix", 380, ygrid=False)
    fig.update_xaxes(title="Predicted", side="bottom")
    fig.update_yaxes(title="Actual", autorange="reversed")
    return fig


def roc_figure(fpr: np.ndarray, tpr: np.ndarray, auc: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random baseline",
                   line=dict(color=AXIS, width=1.5, dash="dot"), hoverinfo="skip")
    )
    fig.add_trace(
        go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Model · AUC {auc:.3f}",
                   line=dict(color=ONE_HUE, width=2.5),
                   fill="tozeroy", fillcolor="rgba(74,144,232,0.12)",
                   hovertemplate="FPR %{x:.3f}<br>TPR %{y:.3f}<extra></extra>")
    )
    fig.update_xaxes(title="False positive rate", range=[0, 1])
    fig.update_yaxes(title="True positive rate", range=[0, 1.02])
    return _base(fig, "ROC curve", 400, xgrid=True)


def feature_weight_bar(frame: pd.DataFrame, cls: str, top_n: int = 12) -> go.Figure:
    subset = frame[frame["class"] == cls].head(top_n).sort_values("weight")
    colour = SENTIMENT_COLORS.get(cls, ONE_HUE)
    fig = go.Figure(
        go.Bar(
            x=subset["weight"], y=subset["feature"], orientation="h",
            marker=dict(color=colour, cornerradius=3),
            hovertemplate="<b>%{y}</b><br>weight %{x:.2f}<extra></extra>",
        )
    )
    fig.update_layout(showlegend=False, bargap=0.32)
    fig.update_xaxes(title="Model weight")
    fig.update_yaxes(title="")
    return _base(
        fig, f"Top “{cls}” signals", max(300, 26 * len(subset) + 80),
        xgrid=True, ygrid=False,
    )


def probability_bar(scores: dict[str, float]) -> go.Figure:
    frame = _order(
        pd.DataFrame({"sentiment": list(scores), "probability": list(scores.values())})
    )
    fig = go.Figure(
        go.Bar(
            x=frame["probability"], y=frame["sentiment"].str.capitalize(),
            orientation="h",
            marker=dict(color=[SENTIMENT_COLORS[s] for s in frame["sentiment"]],
                        cornerradius=3),
            text=[f"{p:.1%}" for p in frame["probability"]],
            textposition="outside",
            textfont=dict(size=12, color=INK_SECONDARY),
            hovertemplate="<b>%{y}</b><br>%{x:.1%}<extra></extra>",
        )
    )
    fig.update_layout(showlegend=False, bargap=0.42)
    fig = _base(fig, None, 185, ygrid=False)
    # A bare value strip: the printed percentages are the scale.
    fig.update_xaxes(
        title="", range=[0, 1.2], showticklabels=False,
        linecolor="rgba(0,0,0,0)", ticks="",
    )
    fig.update_yaxes(title="")
    return fig


def model_comparison(rows: list[dict]) -> go.Figure:
    """Grouped bars comparing algorithms on one axis - never a dual axis."""
    frame = pd.DataFrame(rows)
    fig = go.Figure()
    palette = {"Accuracy": ONE_HUE, "F1": "#86b6ef"}
    for metric, colour in palette.items():
        if metric not in frame:
            continue
        fig.add_trace(
            go.Bar(
                x=frame["model"], y=frame[metric], name=metric,
                marker=dict(color=colour, cornerradius=4),
                text=[f"{v:.1%}" for v in frame[metric]],
                textposition="outside", textfont=dict(size=11.5, color=INK_SECONDARY),
                hovertemplate="<b>%{x}</b><br>" + metric + " %{y:.2%}<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.12)
    fig.update_yaxes(title="Score", tickformat=".0%", range=[0, 1.08])
    fig.update_xaxes(title="")
    return _base(fig, "Algorithm comparison", 380)


# --------------------------------------------------------------------------
# Word cloud
# --------------------------------------------------------------------------
def wordcloud_png(texts: pd.Series, sentiment: str | None = None) -> bytes | None:
    """Word cloud tinted to match the sentiment palette, as PNG bytes.

    Bytes rather than a matplotlib figure so the result caches cleanly - a
    word cloud costs ~2.5s to build, and three of them regenerate on every
    widget change otherwise.
    """
    try:
        from wordcloud import WordCloud
    except ImportError:
        return None

    blob = " ".join(texts.astype(str).head(8000))
    if not blob.strip():
        return None

    from matplotlib.colors import LinearSegmentedColormap

    base = SENTIMENT_COLORS.get(sentiment or "", ONE_HUE)
    cmap = LinearSegmentedColormap.from_list("s", ["#5b6678", base, "#cfe0f7"])

    # Lay out on a smaller canvas and upscale on render: `scale` keeps the
    # output ~1100x460 while cutting layout cost about 2.5x. font_step=2
    # halves the font sizes tried, with no visible difference at this size.
    cloud = WordCloud(
        width=734, height=307, scale=1.5, background_color=SURFACE, colormap=cmap,
        max_words=130, collocations=False, prefer_horizontal=0.92,
        font_step=2, relative_scaling=0.42, margin=2,
    ).generate(blob)

    buffer = io.BytesIO()
    cloud.to_image().save(buffer, format="PNG")
    return buffer.getvalue()
