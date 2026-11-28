"""Design tokens and reusable UI components.

The sentiment palette is a **diverging** scale (negative <-> positive with a
neutral midpoint), not a categorical one. The obvious red/green choice fails
colour-vision-deficiency testing badly - red vs green measures ΔE 4.1 for
deuteranopia, far under the 8.0 target, so the two poles are nearly identical
for red-green colourblind readers (~8% of men).

The palette below was validated with the data-viz palette checker:

    blue #2a78d6  <->  gray #898781  <->  red #d03b3b
    worst-pair CVD ΔE 9.1 (deutan) · normal-vision ΔE 17.8 · all >= 3:1 contrast

Blue therefore carries *positive* and red carries *negative*. Every chart also
labels its classes directly, so colour never carries meaning alone.
"""

from __future__ import annotations

import streamlit as st

# --------------------------------------------------------------------------
# Tokens
# --------------------------------------------------------------------------
SENTIMENT_COLORS = {
    "positive": "#2a78d6",
    "neutral": "#898781",
    "negative": "#d03b3b",
}

SENTIMENT_SOFT = {
    "positive": "#e7f0fc",
    "neutral": "#f0efec",
    "negative": "#fbeaea",
}

SENTIMENT_ICON = {"positive": "▲", "neutral": "■", "negative": "▼"}

INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#ffffff"
PAGE = "#f7f8fa"
BORDER = "rgba(11,11,11,0.10)"

ACCENT = "#e8820c"          # chrome only - never encodes data
ACCENT_DEEP = "#13233f"
SEQUENTIAL = "Blues"        # one hue, light -> dark

FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'


# --------------------------------------------------------------------------
# Global stylesheet
# --------------------------------------------------------------------------
def inject_css() -> None:
    st.markdown(
        f"""
<style>
  :root {{
    --ink: {INK_PRIMARY};
    --ink-2: {INK_SECONDARY};
    --muted: {INK_MUTED};
    --grid: {GRID};
    --surface: {SURFACE};
    --page: {PAGE};
    --border: {BORDER};
    --accent: {ACCENT};
    --accent-deep: {ACCENT_DEEP};
    --pos: {SENTIMENT_COLORS['positive']};
    --neu: {SENTIMENT_COLORS['neutral']};
    --neg: {SENTIMENT_COLORS['negative']};
  }}

  html, body, [class*="st-"] {{ font-family: {FONT}; }}
  .stApp {{ background: var(--page); }}
  .block-container {{ padding-top: 1.6rem; padding-bottom: 4rem; max-width: 1400px; }}
  #MainMenu, footer {{ visibility: hidden; }}
  div[data-testid="stSidebarNav"] {{ display: none; }}

  /* ---------- hero ---------- */
  .hero {{
    background: linear-gradient(135deg, var(--accent-deep) 0%, #24406e 55%, #2a78d6 140%);
    border-radius: 16px;
    padding: 1.6rem 1.9rem;
    margin-bottom: 1.5rem;
    color: #fff;
    box-shadow: 0 10px 28px rgba(19,35,63,.18);
  }}
  .hero h1 {{
    font-size: 1.72rem; font-weight: 650; margin: 0 0 .3rem 0;
    letter-spacing: -.02em; color: #fff; line-height: 1.2;
  }}
  .hero p {{ margin: 0; opacity: .82; font-size: .95rem; max-width: 70ch; }}
  .hero .eyebrow {{
    display: inline-block; font-size: .7rem; font-weight: 600;
    letter-spacing: .13em; text-transform: uppercase;
    opacity: .72; margin-bottom: .55rem;
  }}

  /* ---------- section heading ---------- */
  .sec {{ margin: 1.9rem 0 .9rem 0; }}
  .sec h3 {{
    font-size: 1.06rem; font-weight: 640; margin: 0; color: var(--ink);
    letter-spacing: -.01em;
  }}
  .sec p {{ margin: .2rem 0 0 0; font-size: .86rem; color: var(--muted); }}

  /* ---------- KPI tiles ---------- */
  .kpi-row {{ display: flex; gap: .85rem; flex-wrap: wrap; margin-bottom: .4rem; }}
  .kpi {{
    flex: 1 1 0; min-width: 150px;
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 13px; padding: .95rem 1.05rem;
    box-shadow: 0 1px 2px rgba(11,11,11,.04);
  }}
  .kpi .k-label {{
    font-size: .72rem; font-weight: 600; letter-spacing: .07em;
    text-transform: uppercase; color: var(--muted); margin-bottom: .36rem;
  }}
  .kpi .k-value {{
    font-size: 1.75rem; font-weight: 660; color: var(--ink);
    line-height: 1.06; letter-spacing: -.025em;
  }}
  .kpi .k-sub {{ font-size: .78rem; color: var(--ink-2); margin-top: .26rem; }}
  .kpi.accent {{ border-left: 3px solid var(--accent); }}

  /* ---------- callout ---------- */
  .note {{
    border-radius: 12px; padding: .9rem 1.1rem; margin: .55rem 0 1rem 0;
    font-size: .89rem; line-height: 1.58; border: 1px solid var(--border);
    background: var(--surface);
  }}
  .note.warn  {{ border-left: 3px solid var(--accent);  background: #fff8ef; }}
  .note.info  {{ border-left: 3px solid var(--pos);     background: #f2f7fe; }}
  .note.alert {{ border-left: 3px solid var(--neg);     background: #fdf3f3; }}
  .note b {{ color: var(--ink); }}

  /* ---------- verdict card ---------- */
  .verdict {{
    border-radius: 15px; padding: 1.35rem 1.5rem; text-align: center;
    border: 1px solid var(--border);
  }}
  .verdict .v-icon {{ font-size: 1.5rem; line-height: 1; }}
  .verdict .v-label {{
    font-size: 1.95rem; font-weight: 700; letter-spacing: -.02em;
    margin: .3rem 0 .1rem 0;
  }}
  .verdict .v-conf {{ font-size: .85rem; color: var(--ink-2); }}

  /* ---------- pills ---------- */
  .pill {{
    display: inline-block; padding: .2rem .62rem; border-radius: 999px;
    font-size: .74rem; font-weight: 600; margin-right: .35rem;
    border: 1px solid var(--border);
  }}

  /* ---------- streamlit widget polish ---------- */
  div[data-testid="stMetric"] {{
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 13px; padding: .85rem 1rem;
  }}
  div[data-testid="stMetricValue"] {{
    font-size: 1.5rem; font-weight: 650; letter-spacing: -.02em;
  }}
  div[data-testid="stMetricLabel"] p {{
    font-size: .74rem; font-weight: 600; letter-spacing: .06em;
    text-transform: uppercase; color: var(--muted);
  }}

  .stTabs [data-baseweb="tab-list"] {{ gap: .3rem; border-bottom: 1px solid var(--border); }}
  .stTabs [data-baseweb="tab"] {{
    font-size: .89rem; font-weight: 550; padding: .5rem .95rem;
    border-radius: 9px 9px 0 0;
  }}
  .stTabs [aria-selected="true"] {{ color: var(--accent-deep); }}

  .stButton > button {{
    border-radius: 10px; font-weight: 600; border: 1px solid var(--border);
    transition: transform .06s ease, box-shadow .15s ease;
  }}
  .stButton > button:hover {{ transform: translateY(-1px); box-shadow: 0 4px 12px rgba(11,11,11,.09); }}
  .stButton > button[kind="primary"] {{
    background: var(--accent-deep); border-color: var(--accent-deep); color: #fff;
  }}
  .stButton > button[kind="primary"]:hover {{ background: #1c3157; }}

  section[data-testid="stSidebar"] {{
    background: var(--surface); border-right: 1px solid var(--border);
  }}
  section[data-testid="stSidebar"] .block-container {{ padding-top: 1.2rem; }}

  div[data-testid="stDataFrame"] {{ border-radius: 11px; overflow: hidden; }}
  hr {{ margin: 1.5rem 0; border-color: var(--border); }}
</style>
""",
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# Components
# --------------------------------------------------------------------------
def hero(title: str, subtitle: str, eyebrow: str = "") -> None:
    brow = f'<span class="eyebrow">{eyebrow}</span><br>' if eyebrow else ""
    st.markdown(
        f'<div class="hero">{brow}<h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def section(title: str, caption: str = "") -> None:
    cap = f"<p>{caption}</p>" if caption else ""
    st.markdown(f'<div class="sec"><h3>{title}</h3>{cap}</div>', unsafe_allow_html=True)


def kpi_row(items: list[tuple[str, str, str]], accent_first: bool = False) -> None:
    """Render stat tiles. Each item is (label, value, sub-caption)."""
    cards = []
    for i, (label, value, sub) in enumerate(items):
        cls = "kpi accent" if (accent_first and i == 0) else "kpi"
        sub_html = f'<div class="k-sub">{sub}</div>' if sub else ""
        cards.append(
            f'<div class="{cls}"><div class="k-label">{label}</div>'
            f'<div class="k-value">{value}</div>{sub_html}</div>'
        )
    st.markdown(f'<div class="kpi-row">{"".join(cards)}</div>', unsafe_allow_html=True)


def note(body: str, kind: str = "info") -> None:
    st.markdown(f'<div class="note {kind}">{body}</div>', unsafe_allow_html=True)


def verdict_card(label: str, confidence: float | None = None) -> None:
    colour = SENTIMENT_COLORS.get(label, ACCENT)
    soft = SENTIMENT_SOFT.get(label, "#f0efec")
    icon = SENTIMENT_ICON.get(label, "●")
    conf = (
        f'<div class="v-conf">{confidence:.1%} confidence</div>'
        if confidence is not None
        else ""
    )
    st.markdown(
        f'<div class="verdict" style="background:{soft};border-color:{colour}33">'
        f'<div class="v-icon" style="color:{colour}">{icon}</div>'
        f'<div class="v-label" style="color:{colour}">{label.upper()}</div>'
        f"{conf}</div>",
        unsafe_allow_html=True,
    )


def pill(text: str, sentiment: str | None = None) -> str:
    colour = SENTIMENT_COLORS.get(sentiment or "", INK_SECONDARY)
    soft = SENTIMENT_SOFT.get(sentiment or "", "#f0efec")
    return f'<span class="pill" style="background:{soft};color:{colour}">{text}</span>'
