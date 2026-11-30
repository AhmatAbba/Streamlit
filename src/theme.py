"""Dark design tokens and reusable UI components.

The sentiment palette is a **diverging** scale (negative <-> positive with a
neutral midpoint), not a categorical one. The obvious red/green choice fails
colour-vision-deficiency testing badly, so it is not used.

Dark mode is its own selected palette, validated against the dark surface -
not a flipped copy of the light one. The first dark red tried (#e66767)
collided with the neutral gray at CVD dE 3.9 under protanopia; these steps
were chosen by re-running the validator:

    blue #4a90e8  <->  gray #8f8d86  <->  red #b83232
    on surface #0d1117, all pairs:
      CVD separation   dE 13.1 (deutan)  - target >= 8
      normal vision    dE 16.0           - floor >= 15
      lightness band   all inside 0.48-0.67
      contrast         all >= 3:1

Blue carries *positive* and red carries *negative*. Every chart and meter
also labels its classes directly, so colour never carries meaning alone.
"""

from __future__ import annotations

import streamlit as st

# --------------------------------------------------------------------------
# Sentiment scale (validated - see module docstring)
# --------------------------------------------------------------------------
SENTIMENT_COLORS = {
    "positive": "#4a90e8",
    "neutral": "#8f8d86",
    "negative": "#b83232",
}

SENTIMENT_GLOW = {
    "positive": "rgba(74,144,232,.16)",
    "neutral": "rgba(143,141,134,.16)",
    "negative": "rgba(184,50,50,.18)",
}

SENTIMENT_ICON = {"positive": "▲", "neutral": "■", "negative": "▼"}

# --------------------------------------------------------------------------
# Surfaces & ink
# --------------------------------------------------------------------------
PAGE = "#0d1117"
SURFACE = "#161b22"
SURFACE_2 = "#1c2230"
BORDER = "#2a313c"
BORDER_SOFT = "rgba(255,255,255,.07)"

INK_PRIMARY = "#e9edf4"
INK_SECONDARY = "#9aa6b8"
INK_MUTED = "#6d7888"

GRID = "#232a35"
AXIS = "#39414e"

ACCENT = "#7c5cff"       # chrome only - never encodes data
ACCENT_2 = "#4a90e8"
GRADIENT = f"linear-gradient(90deg, {ACCENT} 0%, {ACCENT_2} 100%)"

# Sequential ramp for magnitude grids on a dark surface: one hue, dark -> light
# (the light-mode "Blues" ramp would read inverted against this background).
SEQUENTIAL_DARK = [
    [0.0, "#11161f"], [0.2, "#15263c"], [0.4, "#1b3a5e"],
    [0.6, "#245384"], [0.8, "#3570b4"], [1.0, "#4a90e8"],
]

FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
MONO = 'ui-monospace, "SF Mono", "Cascadia Code", Consolas, monospace'


def inject_css() -> None:
    st.markdown(
        f"""
<style>
  :root {{
    --page:{PAGE}; --surface:{SURFACE}; --surface-2:{SURFACE_2};
    --border:{BORDER}; --border-soft:{BORDER_SOFT};
    --ink:{INK_PRIMARY}; --ink-2:{INK_SECONDARY}; --muted:{INK_MUTED};
    --accent:{ACCENT}; --accent-2:{ACCENT_2};
    --pos:{SENTIMENT_COLORS['positive']};
    --neu:{SENTIMENT_COLORS['neutral']};
    --neg:{SENTIMENT_COLORS['negative']};
  }}

  .stApp {{ background: var(--page); }}
  html, body, [class*="st-"] {{ font-family: {FONT}; color: var(--ink); }}
  .block-container {{ padding-top: 1.4rem; padding-bottom: 4rem; max-width: 1500px; }}
  #MainMenu, footer, div[data-testid="stSidebarNav"] {{ display: none; }}

  /* ---------- page header ---------- */
  .pghead {{ margin-bottom: .2rem; }}
  .pghead h1 {{
    font-size: 2.45rem; font-weight: 720; letter-spacing: -.035em;
    margin: 0 0 .55rem 0; color: #fff; line-height: 1.08;
  }}
  .pghead .rule {{
    height: 3px; width: 155px; border-radius: 3px; background: {GRADIENT};
    margin: .85rem 0 0 0;
  }}
  .pghead p {{
    margin: 0; color: var(--ink-2); font-size: .97rem; max-width: 92ch;
    line-height: 1.55;
  }}

  /* ---------- section label ---------- */
  .sec {{ margin: 1.5rem 0 .7rem 0; }}
  .sec h3 {{ font-size: 1.12rem; font-weight: 650; margin: 0; color: #fff;
             letter-spacing: -.015em; }}
  .sec p  {{ margin: .22rem 0 0 0; font-size: .85rem; color: var(--muted); }}

  .eyebrow {{
    font-size: .7rem; font-weight: 650; letter-spacing: .13em;
    text-transform: uppercase; color: var(--muted); margin-bottom: .5rem;
  }}

  /* ---------- prediction card ---------- */
  .pcard {{
    position: relative; background: var(--surface); border: 1px solid var(--border);
    border-radius: 14px; padding: 1.35rem 1.5rem 1.45rem; overflow: hidden;
  }}
  .pcard::before {{
    content:""; position:absolute; inset:0 0 auto 0; height:3px; background:{GRADIENT};
  }}
  .pcard .plabel {{
    font-size: 2.1rem; font-weight: 720; letter-spacing: -.03em;
    margin: .55rem 0 .3rem 0; line-height: 1.05;
  }}
  .pcard .pconf {{ font-size: .92rem; color: var(--ink-2); }}
  .pcard .pconf b {{ color: var(--ink); font-weight: 650; }}
  .ppill {{
    display: inline-flex; align-items: center; gap: .4rem;
    padding: .3rem .78rem; border-radius: 999px;
    font-size: .8rem; font-weight: 620; border: 1px solid;
  }}
  .ppill .dot {{ width:6px; height:6px; border-radius:50%; background: currentColor; }}

  /* ---------- probability meters ---------- */
  .meter {{ margin-top: .95rem; }}
  .meter .mrow {{
    display:flex; justify-content:space-between; align-items:baseline;
    font-size:.87rem; margin-bottom:.3rem;
  }}
  .meter .mname {{ color: var(--ink-2); }}
  .meter .mval  {{ color: var(--ink); font-weight: 650; font-variant-numeric: tabular-nums; }}
  .meter .track {{
    height:6px; border-radius:4px; background: var(--surface-2);
    overflow:hidden; margin-bottom:.95rem;
  }}
  .meter .fill {{ height:100%; border-radius:4px; }}

  /* ---------- token chips ---------- */
  .chips {{ display:flex; flex-wrap:wrap; gap:.4rem; }}
  .chip {{
    font-family:{MONO}; font-size:.8rem; padding:.3rem .6rem;
    background: var(--surface-2); border:1px solid var(--border);
    border-radius:7px; color: var(--ink);
  }}
  .chip.drop {{ color: var(--muted); text-decoration: line-through; opacity:.55; }}

  .codebox {{
    font-family:{MONO}; font-size:.84rem; line-height:1.7;
    background: var(--surface); border:1px solid var(--border);
    border-radius:10px; padding:.85rem 1rem; color: var(--ink);
    white-space: pre-wrap; word-break: break-word;
  }}

  /* ---------- KPI tiles ---------- */
  .kpi-row {{ display:flex; gap:.8rem; flex-wrap:wrap; }}
  .kpi {{
    flex:1 1 0; min-width:140px; background: var(--surface);
    border:1px solid var(--border); border-radius:12px; padding:.9rem 1rem;
  }}
  .kpi .k-label {{
    font-size:.69rem; font-weight:650; letter-spacing:.09em;
    text-transform:uppercase; color: var(--muted); margin-bottom:.35rem;
  }}
  .kpi .k-value {{ font-size:1.62rem; font-weight:680; color:#fff;
                   letter-spacing:-.028em; line-height:1.06; }}
  .kpi .k-sub {{ font-size:.76rem; color: var(--ink-2); margin-top:.24rem; }}
  .kpi.accent {{ border-left:3px solid var(--accent); }}

  /* ---------- callouts ---------- */
  .note {{
    border-radius:11px; padding:.85rem 1.05rem; margin:.5rem 0 1rem 0;
    font-size:.88rem; line-height:1.6; background: var(--surface);
    border:1px solid var(--border); color: var(--ink-2);
  }}
  .note b {{ color: var(--ink); }}
  .note code {{ font-family:{MONO}; font-size:.84em; color:#c3d0e8;
                background: var(--surface-2); padding:.07em .35em; border-radius:4px; }}
  .note.warn  {{ border-left:3px solid var(--accent); }}
  .note.info  {{ border-left:3px solid var(--pos); }}
  .note.alert {{ border-left:3px solid var(--neg); }}

  /* ---------- streamlit widgets ---------- */
  .stTabs [data-baseweb="tab-list"] {{
    gap:1.5rem; border-bottom:1px solid var(--border); background:transparent;
  }}
  .stTabs [data-baseweb="tab"] {{
    background:transparent; padding:.55rem 0; font-size:.93rem;
    font-weight:550; color: var(--ink-2);
  }}
  .stTabs [aria-selected="true"] {{ color:#fff; }}
  .stTabs [data-baseweb="tab-highlight"] {{ background: var(--accent); height:2px; }}

  section[data-testid="stSidebar"] {{
    background: #0b0f16; border-right:1px solid var(--border);
  }}
  section[data-testid="stSidebar"] h2 {{
    font-size:1.02rem; font-weight:650; color:#fff; letter-spacing:-.01em;
  }}

  div[data-testid="stMetric"] {{
    background: var(--surface); border:1px solid var(--border);
    border-radius:12px; padding:.8rem .95rem;
  }}
  div[data-testid="stMetricValue"] {{ font-size:1.42rem; font-weight:660; color:#fff; }}
  div[data-testid="stMetricLabel"] p {{
    font-size:.71rem; font-weight:650; letter-spacing:.07em;
    text-transform:uppercase; color: var(--muted);
  }}

  .stButton > button {{
    border-radius:9px; font-weight:560; font-size:.84rem;
    background: var(--surface); border:1px solid var(--border); color: var(--ink);
    text-align:left; transition: border-color .15s ease, background .15s ease;
  }}
  .stButton > button:hover {{ border-color: var(--accent); background: var(--surface-2); color:#fff; }}
  .stButton > button[kind="primary"] {{
    background: var(--accent); border-color: var(--accent); color:#fff; font-weight:620;
  }}
  .stButton > button[kind="primary"]:hover {{ background:#6b4bf0; border-color:#6b4bf0; }}

  .stTextArea textarea, .stTextInput input {{
    background: var(--surface) !important; border:1px solid var(--border) !important;
    border-radius:10px !important; color: var(--ink) !important; font-size:.92rem !important;
  }}
  .stTextArea textarea:focus {{ border-color: var(--accent) !important; }}

  div[data-testid="stDataFrame"] {{ border-radius:10px; overflow:hidden; }}
  hr {{ border-color: var(--border); margin:1.3rem 0; }}
  .stAlert {{ border-radius:10px; }}
</style>
""",
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# Components
# --------------------------------------------------------------------------
def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="pghead"><h1>{title}</h1><div class="rule"></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<p style="color:{INK_SECONDARY};font-size:.97rem;max-width:92ch;'
        f'line-height:1.55;margin:.9rem 0 0 0;">{subtitle}</p>',
        unsafe_allow_html=True,
    )


def section(title: str, caption: str = "") -> None:
    cap = f"<p>{caption}</p>" if caption else ""
    st.markdown(f'<div class="sec"><h3>{title}</h3>{cap}</div>', unsafe_allow_html=True)


def eyebrow(text: str) -> None:
    st.markdown(f'<div class="eyebrow">{text}</div>', unsafe_allow_html=True)


def prediction_card(label: str, confidence: float | None) -> None:
    colour = SENTIMENT_COLORS.get(label, ACCENT_2)
    glow = SENTIMENT_GLOW.get(label, "rgba(124,92,255,.15)")
    conf = (
        f'<div class="pconf">Model Confidence: <b>{confidence:.1%}</b></div>'
        if confidence is not None
        else '<div class="pconf">Confidence unavailable for this estimator</div>'
    )
    st.markdown(
        f'<div class="pcard">'
        f'<span class="ppill" style="color:{colour};border-color:{colour}55;'
        f'background:{glow};"><span class="dot"></span>{label.capitalize()} Sentiment</span>'
        f'<div class="plabel" style="color:{colour}">{label.capitalize()}</div>'
        f"{conf}</div>",
        unsafe_allow_html=True,
    )


def probability_meters(scores: dict[str, float]) -> None:
    """Horizontal meters, one per class, ordered negative -> positive."""
    order = ["negative", "neutral", "positive"]
    rows = []
    for name in order:
        if name not in scores:
            continue
        value = scores[name]
        colour = SENTIMENT_COLORS[name]
        rows.append(
            f'<div class="mrow"><span class="mname">{name.capitalize()}</span>'
            f'<span class="mval">{value:.1%}</span></div>'
            f'<div class="track"><div class="fill" style="width:{max(value * 100, 0.8):.2f}%;'
            f'background:{colour}"></div></div>'
        )
    st.markdown(f'<div class="meter">{"".join(rows)}</div>', unsafe_allow_html=True)


def token_chips(tokens: list[str], dropped: list[str] | None = None) -> None:
    chips = [f'<span class="chip">{t}</span>' for t in tokens]
    chips += [f'<span class="chip drop">{t}</span>' for t in (dropped or [])]
    st.markdown(f'<div class="chips">{"".join(chips)}</div>', unsafe_allow_html=True)


def code_box(text: str) -> None:
    st.markdown(f'<div class="codebox">{text or "(empty after cleaning)"}</div>',
                unsafe_allow_html=True)


def kpi_row(items: list[tuple[str, str, str]], accent_first: bool = False) -> None:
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
