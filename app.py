"""StockTwins dashboard. Reads the files saved by build_data.py; downloads nothing."""
import base64
import html
import json
import os
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, confusion_matrix, silhouette_samples,
                             silhouette_score)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from features import (FEATURES, MARKET, RETURN_FEATURES, clip_outliers, comovement_space,
                      recent_volatility, residual_returns, return_features)
from models import (MODELS, REG_MODELS, build_model, build_regressor, cross_validate_model,
                    cross_validate_regression, per_sector, regression_scores, scores, uses_comovement)

st.set_page_config(page_title="StockTwins", layout="wide",
                   page_icon="assets/favicon.png" if os.path.exists("assets/favicon.png") else "📊")

# ---------------------------------------------------------------- team
TEAM = {
    "mahad": {"name": "Muhammad Mahad Mahmood", "short": "Mahad · Group Leader", "roll": "24L-2548",
              "role": "Group Leader", "title": "Project lead · data engineering · evaluation",
              "colour": "#e0455e", "initials": "MM",
              "headline": "Led the project, built the data pipeline and validated the results",
              "work": ["Project idea, research question and proposal",
                       "Designed the full pipeline and the app's structure",
                       "Collected company list and sectors (Wikipedia) and daily prices (Yahoo Finance)",
                       "Cleaning: short histories, gaps, outliers; daily returns",
                       "Accuracy testing: cross-validation and leakage check (91.4%)",
                       "Model evaluation, final integration and deployment"],
              "files": ["build_data.py", "app.py", "run_app.py"],
              "steps": [1, 2, 3, 10]},
    "shaheer": {"name": "Shaheer Ahmed", "short": "Shaheer · ML Engineer", "roll": "25L-2606",
                "role": "ML Engineer", "title": "Prediction models", "colour": "#f2b950", "initials": "SA",
                "headline": "Built the prediction and forecasting models",
                "work": ["Co-movement features (market-adjusted returns)",
                         "Classifiers: logistic regression, SVM, k-NN, gradient boosting",
                         "Risk forecast: linear regression for 2025 (R², MSE)",
                         "Model lab: live predictions",
                         "Company explorer: behaviour twins"],
                "files": ["models.py", "app.py (model lab, risk forecast, company explorer)"],
                "steps": [7, 8, 9]},
    "abdullah": {"name": "Abdullah Tahir", "short": "Abdullah · Insights Analyst", "roll": "25L-2549",
                 "role": "Insights Analyst", "title": "Features, exploration and clustering", "colour": "#4fc3c8",
                 "initials": "AT", "headline": "Turned the data into behaviour groups",
                 "work": ["The 9 behaviour measures",
                          "Exploratory data analysis",
                          "Standardising the measures",
                          "k-means clustering and choosing k",
                          "Cluster map, group profiles and 2020 crash test"],
                 "files": ["features.py", "app.py (explore data, clusters, crash test)"],
                 "steps": [4, 5, 6]},
}
PAGE_OWNER = {"Overview": "mahad", "Data pipeline": "mahad", "Explore data": "abdullah",
              "Clusters": "abdullah", "Company explorer": "shaheer", "Crash test": "abdullah",
              "Model evaluation": "mahad", "Model lab": "shaheer", "Risk forecast": "shaheer",
              "Team": "mahad"}


def member_card(key, compact=False):
    m = TEAM[key]; lead = False
    items = "".join(f"<li>{html.escape(w)}</li>" for w in m["work"])
    files = " · ".join(f"<code>{html.escape(f)}</code>" for f in m["files"])
    return (f'<div class="member{" lead" if lead else ""}{" compact" if compact else ""}" style="--c:{m["colour"]}">'
            f'<div class="big">{m["initials"]}</div>'
            f'<div class="nm">{html.escape(m["name"])}</div><span class="rl">{html.escape(m["role"])}</span>'
            f'<div class="rn">Roll no. {m["roll"]} · {html.escape(m["title"])}</div>'
            f'<div class="hl">{html.escape(m["headline"])}</div><ul>{items}</ul>'
            f'<div class="rn" style="margin-top:10px">Files: {files}</div></div>')


def team_layout():
    """Three equal cards, side by side."""
    st.markdown(f'<div class="team">{"".join(member_card(k) for k in TEAM)}</div>', unsafe_allow_html=True)


def image_b64(path):
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except OSError:
        return ""


LOGO = image_b64("assets/logo_256.png")


def logo_html(size):
    if LOGO:
        return (f'<img src="data:image/png;base64,{LOGO}" width="{size}" height="{size}" '
                f'style="border-radius:{round(size / 4.5)}px">')
    return "📊"


def owner_badge(key):
    m = TEAM[key]
    return (f'<span class="owner" style="--c:{m["colour"]}"><span class="av">{m["initials"]}</span>'
            f'{html.escape(m["name"])} <em>({html.escape(m["role"])})</em></span>')


# Plain-English name, display format and meaning of each measure.
MEASURES = {
    "ann_return": ("Yearly return", "{:.1%}", "average daily return x 252"),
    "ann_vol": ("Volatility (bumpiness)", "{:.1%}", "std. dev. of daily returns x √252"),
    "return_per_risk": ("Return per unit of risk", "{:.2f}", "yearly return ÷ volatility"),
    "beta": ("Beta (market sensitivity)", "{:.2f}", "covariance with market ÷ market variance"),
    "market_corr": ("Correlation with market", "{:.2f}", "how closely it follows the S&P 500"),
    "skew": ("Skew (lopsidedness)", "{:.2f}", "negative means bigger sudden falls"),
    "kurtosis": ("Kurtosis (extreme days)", "{:.1f}", "higher means more extreme days"),
    "max_drawdown": ("Worst fall from a peak", "{:.1%}", "lowest value of price ÷ earlier peak - 1"),
    "log_volume": ("Trading volume (log)", "{:.1f}", "log of average shares traded per day"),
}
LABEL = {key: value[0] for key, value in MEASURES.items()}
# Maroon-and-black theme. Group colours stay clearly different on a black page.
MAROON = "#a3243b"
PALETTE = ["#e0455e", "#f2b950", "#ffffff", "#4fc3c8", "#ff8a5c", "#b18cf0",
           "#8fd36b", "#6ea8ff", "#f78fc4", "#c9a27a", "#9aa5b1", "#d9e86a"]
HEAT = ["#0b0809", "#4a0f1c", "#8c1d33", "#d0405a", "#ffd0d6"]
DIVERGE = ["#7fb6ff", "#28425f", "#151011", "#7d1a2e", "#ff5c75"]
pio.templates["maroon"] = go.layout.Template(pio.templates["plotly_dark"])
pio.templates["maroon"].layout.update(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.02)", font_color="#ffffff",
    font_family="Inter, Segoe UI, sans-serif", colorway=PALETTE, title_font_color="#ffffff",
    title_font_size=15, hoverlabel=dict(bgcolor="#2a0d14", bordercolor="#e0455e"),
    xaxis=dict(gridcolor="rgba(255,255,255,0.07)", zerolinecolor="rgba(255,255,255,0.15)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.07)", zerolinecolor="rgba(255,255,255,0.15)"))
pio.templates.default = "maroon"
px.defaults.template = "maroon"
px.defaults.color_discrete_sequence = PALETTE
px.defaults.color_continuous_scale = HEAT
PERIODS = {
    "2019 (before)": ("2019-01-01", "2019-12-31"),
    "2020 (crash year)": ("2020-01-01", "2020-12-31"),
    "2021-2025 (after)": ("2021-01-01", "2025-12-31"),
}
CRASH = ("2020-02-20", "2020-03-23")


# ---------------------------------------------------------------- look and feel
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --m:#a3243b; --m2:#e0455e; --glass:rgba(255,255,255,0.035); --line:rgba(224,69,94,0.28); }
html, body, .stApp, [data-testid="stMarkdownContainer"], button, input { font-family: 'Inter', 'Segoe UI', sans-serif; }
.stApp {
  background:
    radial-gradient(1100px 520px at 90% -8%, rgba(163,36,59,0.38), transparent 60%),
    radial-gradient(900px 520px at -12% 105%, rgba(163,36,59,0.22), transparent 60%),
    #0b0809;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1350px; }
h1, h2, h3, h4 { font-family: 'Space Grotesk', 'Segoe UI', sans-serif !important; letter-spacing: -0.02em; }
h3 { margin-top: 0.6rem; }

/* sidebar navigation */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #22070f 0%, #0b0809 85%); border-right: 1px solid var(--line); }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 4px; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  width: 100%; padding: 9px 12px; border-radius: 11px; border: 1px solid transparent;
  transition: all .18s ease; margin: 0;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(224,69,94,0.12); border-color: var(--line); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: linear-gradient(90deg, rgba(163,36,59,0.95), rgba(163,36,59,0.35));
  border-color: var(--m2); box-shadow: 0 0 22px rgba(224,69,94,0.35);
}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child,
[data-testid="stSidebar"] [role="radiogroup"] label > span:first-child { display: none; }
[data-testid="stSidebar"] [role="radiogroup"] label p { font-size: 0.95rem; font-weight: 500; }
.brand { display:flex; align-items:center; gap:10px; margin: 4px 0 18px; }
.brand .logo { width:38px; height:38px; border-radius:11px; display:grid; place-items:center; font-size:20px;
  background: linear-gradient(135deg, #e0455e, #5a0f1f); box-shadow: 0 0 20px rgba(224,69,94,.45); }
.brand .name { font-family:'Space Grotesk','Segoe UI',sans-serif; font-weight:700; font-size:1.35rem; line-height:1; }
.brand .tag { font-size:.72rem; color:#d9a4ae; letter-spacing:.08em; text-transform:uppercase; }

/* cards around charts, metrics and containers */
[data-testid="stPlotlyChart"], [data-testid="stMetric"], [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {
  background: var(--glass); border: 1px solid var(--line); border-radius: 18px;
}
[data-testid="stPlotlyChart"] { padding: 6px 6px 2px; box-shadow: 0 10px 30px rgba(0,0,0,0.35); }
[data-testid="stMetric"] { padding: 14px 18px; transition: transform .2s, box-shadow .2s; }
[data-testid="stMetric"]:hover, [data-testid="stPlotlyChart"]:hover { box-shadow: 0 12px 34px rgba(163,36,59,0.30); }
[data-testid="stMetricValue"] { font-family: 'Space Grotesk','Segoe UI',sans-serif; font-weight: 700; }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 14px; overflow: hidden; }
[data-testid="stExpander"] details { border: 1px solid var(--line); border-radius: 14px; background: var(--glass); }

/* tabs */
[data-baseweb="tab-list"] { gap: 6px; }
[data-baseweb="tab"] { background: var(--glass); border: 1px solid var(--line) !important; border-radius: 11px; padding: 8px 16px !important; }
[data-baseweb="tab"][aria-selected="true"] { background: linear-gradient(90deg, #a3243b, #c9344e); }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none; }

/* section switcher */
[data-testid="stButtonGroup"] button { background: var(--glass); border:1px solid var(--line) !important; color:#fff; border-radius: 11px !important; padding: 6px 16px; }
[data-testid="stButtonGroup"] button[aria-checked="true"], [data-testid="stButtonGroup"] button[kind*="Active"] { background: linear-gradient(90deg, #a3243b, #c9344e) !important; }
[data-testid="stButtonGroup"] button, [data-testid="stButtonGroup"] button * { color: #ffffff !important; opacity: 1 !important; }

/* buttons */
.stButton button, [data-testid="stFormSubmitButton"] button, .stDownloadButton button, .stLinkButton a {
  background: linear-gradient(90deg, #a3243b, #e0455e) !important; color: #fff !important; border: 0 !important;
  border-radius: 12px !important; font-weight: 700 !important; box-shadow: 0 6px 22px rgba(224,69,94,0.35);
  transition: transform .15s ease;
}
.stButton button:hover, [data-testid="stFormSubmitButton"] button:hover { transform: translateY(-2px); }
[data-testid="stForm"] { border: 1px solid var(--line); border-radius: 18px; background: var(--glass); }

/* custom blocks */
@keyframes rise { from { opacity:0; transform: translateY(14px); } to { opacity:1; transform:none; } }
@keyframes shine { 0% { background-position: 0% 50%; } 100% { background-position: 200% 50%; } }
@keyframes pulse { 0%,100% { box-shadow: 0 0 0 0 rgba(224,69,94,.5); } 50% { box-shadow: 0 0 0 8px rgba(224,69,94,0); } }
.hero { position:relative; overflow:hidden; padding: 34px 38px; border-radius: 26px; margin-bottom: 22px;
  border: 1px solid var(--line);
  background: linear-gradient(135deg, rgba(163,36,59,0.55), rgba(20,6,10,0.85) 55%, rgba(163,36,59,0.25));
  box-shadow: 0 20px 60px rgba(0,0,0,0.5); animation: rise .6s ease both; }
.hero::after { content:""; position:absolute; right:-80px; top:-80px; width:320px; height:320px; border-radius:50%;
  background: radial-gradient(circle, rgba(255,255,255,0.13), transparent 65%); }
.eyebrow { display:inline-flex; align-items:center; gap:8px; font-size:.75rem; letter-spacing:.14em; text-transform:uppercase;
  color:#ffd3da; padding:6px 12px; border-radius:999px; border:1px solid rgba(255,255,255,.18); background:rgba(0,0,0,.25); }
.eyebrow .dot { width:8px; height:8px; border-radius:50%; background:#e0455e; animation: pulse 2s infinite; }
.hero-title { font-family:'Space Grotesk','Segoe UI',sans-serif; font-weight:700; font-size: 3.4rem; line-height:1.02; margin: 16px 0 10px;
  background: linear-gradient(90deg, #ffffff, #ffc2cc, #e0455e, #ffffff); background-size: 200% auto;
  -webkit-background-clip: text; background-clip: text; color: transparent; animation: shine 6s linear infinite; }
.hero-sub { font-size: 1.08rem; color: #f3dfe3; max-width: 820px; line-height:1.6; }
.pills { display:flex; flex-wrap:wrap; gap:8px; margin-top: 18px; }
.pills span { font-size:.82rem; padding:6px 12px; border-radius:999px; background:rgba(0,0,0,.35); border:1px solid var(--line); }
.page-head { margin: 0 0 18px; animation: rise .5s ease both; }
.page-head .icon { display:inline-grid; place-items:center; width:46px; height:46px; border-radius:14px; font-size:22px;
  background: linear-gradient(135deg, #e0455e, #4a0f1c); box-shadow: 0 0 24px rgba(224,69,94,.4); margin-right:14px; vertical-align: middle; }
.page-head .t { font-family:'Space Grotesk','Segoe UI',sans-serif; font-size:2.2rem; font-weight:700; vertical-align: middle; }
.page-head .s { color:#e8c9cf; margin-top:8px; font-size:1.02rem; }
.kpis { display:grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap:14px; margin: 6px 0 18px; }
.kpi { position:relative; padding:18px 20px; border-radius:18px; border:1px solid var(--line); background: var(--glass);
  overflow:hidden; animation: rise .55s ease both; }
.kpi::before { content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background: linear-gradient(#e0455e, #a3243b); }
.kpi-l { font-size:.78rem; letter-spacing:.08em; text-transform:uppercase; color:#d9a4ae; }
.kpi-v { font-family:'Space Grotesk','Segoe UI',sans-serif; font-size:2.1rem; font-weight:700; margin-top:4px; }
.kpi-n { font-size:.84rem; color:#cfb5ba; margin-top:2px; }
.bar { height:6px; border-radius:6px; background: rgba(255,255,255,.08); margin-top:10px; overflow:hidden; }
.bar > div { height:100%; border-radius:6px; background: linear-gradient(90deg, #a3243b, #ff6b84); }
.callout { padding: 14px 18px; border-radius: 16px; margin: 8px 0 18px; border:1px solid var(--line);
  background: linear-gradient(90deg, rgba(163,36,59,0.35), rgba(163,36,59,0.08)); animation: rise .5s ease both; }
.section { display:flex; align-items:center; gap:12px; margin: 26px 0 10px; }
.section .t { font-family:'Space Grotesk','Segoe UI',sans-serif; font-size:1.45rem; font-weight:700; }
.section::after { content:""; flex:1; height:1px; background: linear-gradient(90deg, var(--line), transparent); }
.steps { display:grid; grid-template-columns: repeat(8, 1fr); gap:12px; margin: 8px 0 20px; }
.step { position:relative; padding:16px 14px; border-radius:16px; border:1px solid var(--line); background: var(--glass); animation: rise .5s ease both; }
.step:not(:last-child)::after { content:"➜"; position:absolute; right:-13px; top:42%; color:#e0455e; font-size:15px; }
.step .n { font-family:'Space Grotesk','Segoe UI',sans-serif; font-size:1.6rem; font-weight:700; color:#e0455e; }
.step .h { font-weight:700; margin-top:2px; }
.step .d { font-size:.8rem; color:#d8c0c5; margin-top:6px; min-height:52px; }
.step code { font-size:.72rem; background: rgba(0,0,0,.4); color:#ffc2cc; padding:2px 6px; border-radius:6px; }
.result { padding: 24px 26px; border-radius: 22px; border:1px solid var(--m2);
  background: linear-gradient(135deg, rgba(163,36,59,0.65), rgba(20,6,10,0.9)); box-shadow: 0 0 40px rgba(224,69,94,0.25);
  animation: rise .5s ease both; }
.result .l { font-size:.8rem; letter-spacing:.1em; text-transform:uppercase; color:#ffd3da; }
.result .v { font-family:'Space Grotesk','Segoe UI',sans-serif; font-size: 2.3rem; font-weight:700; margin: 4px 0; }
.result .s { color:#f0d6db; }
.ok { color:#8fd36b; font-weight:700; } .no { color:#ff8a8a; font-weight:700; }
.mini { display:grid; grid-template-columns: repeat(3, 1fr); gap:8px; margin: 10px 0; }
.mini div { background: rgba(0,0,0,.3); border:1px solid var(--line); border-radius:12px; padding:7px 8px; min-width:0; }
.mini .l { font-size:.7rem; color:#d9a4ae; text-transform:uppercase; letter-spacing:.06em; }
.mini .v { font-family:'Space Grotesk','Segoe UI',sans-serif; font-size:1.15rem; font-weight:700; }
.owner { display:inline-flex; align-items:center; gap:8px; padding:5px 12px 5px 5px; border-radius:999px;
  border:1px solid var(--c); background: rgba(0,0,0,.35); font-size:.85rem; font-weight:600; }
.owner em { font-style:normal; color: var(--c); font-weight:700; }
.owner .av { width:26px; height:26px; border-radius:50%; display:grid; place-items:center; font-size:.7rem; font-weight:800;
  background: var(--c); color:#14070b; }
.team { display:grid; grid-template-columns: repeat(3, 1fr); gap:16px; margin: 8px 0 18px; }
.member { position:relative; padding:22px; border-radius:22px; border:1px solid var(--c); overflow:hidden;
  background: linear-gradient(160deg, color-mix(in srgb, var(--c) 28%, transparent), rgba(15,6,9,.9) 60%); animation: rise .55s ease both; }
.member .big { width:62px; height:62px; border-radius:18px; display:grid; place-items:center; font-family:'Space Grotesk','Segoe UI',sans-serif;
  font-weight:800; font-size:1.4rem; background: var(--c); color:#14070b; box-shadow: 0 0 26px color-mix(in srgb, var(--c) 60%, transparent); }
.member .nm { font-family:'Space Grotesk','Segoe UI',sans-serif; font-size:1.3rem; font-weight:700; margin-top:12px; }
.member .rl { display:inline-block; margin-top:6px; padding:3px 10px; border-radius:999px; font-size:.78rem; font-weight:800;
  letter-spacing:.06em; text-transform:uppercase; background: var(--c); color:#14070b; }
.member .rn { color:#e8cdd2; font-size:.85rem; margin-top:6px; }
.member ul { margin: 12px 0 0 0; padding-left: 18px; font-size:.9rem; line-height:1.55; }
.team2 { display:grid; grid-template-columns: 1.55fr 1fr; gap:16px; margin: 8px 0 18px; }
.team2 .stack { display:grid; gap:16px; }
.team2 .member.lead { height:100%; box-sizing:border-box; padding:28px; }
.team2 .member.lead .nm { font-size:1.6rem; } .team2 .member.lead ul { font-size:.98rem; columns: 2; column-gap: 26px; }
.member.compact { padding:18px; } .member.compact .big { width:48px; height:48px; font-size:1.1rem; border-radius:14px; }
.member.compact ul { font-size:.86rem; }
.member .hl { margin-top:10px; font-weight:700; color: var(--c); }
@media (max-width: 1100px) { .team2 { grid-template-columns: 1fr; } .team2 .member.lead ul { columns: 1; } }
.member .crown { position:absolute; top:16px; right:18px; font-size:1.6rem; }
.member.lead { box-shadow: 0 0 40px rgba(224,69,94,.35); }
.strip { display:flex; flex-wrap:wrap; gap:10px; margin: 4px 0 16px; align-items:center; }
.strip .lbl { font-size:.78rem; letter-spacing:.1em; text-transform:uppercase; color:#d9a4ae; margin-right:4px; }
.hero-logo { position:absolute; right:34px; top:30px; filter: drop-shadow(0 0 30px rgba(224,69,94,.55)); z-index:2; }
@media (max-width: 1100px) { .team { grid-template-columns: 1fr; } .hero-logo { display:none; } }
.explain { display:flex; gap:8px; align-items:flex-start; margin: 10px 2px 6px; font-size:.9rem; line-height:1.45; color:#f1dde1; }
.explain span { flex:none; width:20px; height:20px; border-radius:50%; display:grid; place-items:center; font-size:.75rem;
  background: rgba(224,69,94,.25); border:1px solid var(--m2); color:#fff; margin-top:1px; }
.footer { text-align:center; color:#a98990; font-size:.8rem; margin: 40px 0 10px; }
@media (max-width: 1100px) { .steps { grid-template-columns: repeat(2, 1fr); } .step::after { display:none; } .hero-title { font-size: 2.4rem; } }
</style>
"""


def rich(text):
    """Escape text, then turn **bold** into HTML bold."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(str(text)))


def page_header(icon, title, subtitle="", owner=None):
    badge = f'<div style="margin-top:10px">{owner_badge(owner)}</div>' if owner else ""
    st.markdown(f'<div class="page-head"><span class="icon">{icon}</span><span class="t">{rich(title)}</span>'
                f'<div class="s">{rich(subtitle)}</div>{badge}</div>', unsafe_allow_html=True)


def section(title):
    st.markdown(f'<div class="section"><span class="t">{rich(title)}</span></div>', unsafe_allow_html=True)


def kpis(items):
    """items: (label, value, note, optional share 0-1 for a progress bar)."""
    cells = []
    for i, item in enumerate(items):
        label, value, note = item[:3]
        bar = ""
        if len(item) > 3 and item[3] is not None:
            bar = f'<div class="bar"><div style="width:{max(0, min(1, item[3])) * 100:.0f}%"></div></div>'
        cells.append(f'<div class="kpi" style="animation-delay:{i * 70}ms"><div class="kpi-l">{rich(label)}</div>'
                     f'<div class="kpi-v">{rich(value)}</div><div class="kpi-n">{rich(note)}</div>{bar}</div>')
    st.markdown(f'<div class="kpis">{"".join(cells)}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- data and models
@st.cache_data
def load_data():
    features = pd.read_csv("data/features.csv", index_col=0)
    returns = pd.read_csv("data/returns.csv.gz", index_col=0, parse_dates=True)
    return features, returns


def load_record():
    if not os.path.exists("data/pipeline.json"):
        return None
    with open("data/pipeline.json", encoding="utf-8") as f:
        return json.load(f)


def kmeans_labels(X, k):
    return KMeans(n_clusters=k, n_init=30, random_state=42).fit_predict(X)


def describe_group(z, sectors):
    """A short readable name: how bumpy the group is + its most common sector."""
    if z["ann_vol"] < -0.4:
        risk = "Calm"
    elif z["ann_vol"] > 0.4:
        risk = "Bumpy"
    else:
        risk = "Middle-risk"
    top = sectors.value_counts()
    return f"{risk} · mostly {top.index[0]}"


@st.cache_data
def company_space(_returns, tickers, version):
    """Co-movement space: market-adjusted daily moves, standardised, PCA to 10 patterns, length 1."""
    space, share = comovement_space(_returns, list(tickers))
    return space, share


@st.cache_data
def cluster_companies(features, _space, k, version):
    """k-means on the co-movement space, groups numbered from calmest to bumpiest.

    The sectors are never used to make the groups; they are only used afterwards to name them.
    """
    space = _space.loc[features.index]
    raw = kmeans_labels(space.to_numpy(), k)
    z = pd.DataFrame(StandardScaler().fit_transform(features[FEATURES]), index=features.index, columns=FEATURES)
    order = features.groupby(raw)["ann_vol"].mean().sort_values().index
    names = {
        old: f"C{new + 1:02d} · {describe_group(z[raw == old].mean(), features.loc[raw == old, 'sector'])}"
        for new, old in enumerate(order)
    }
    df = features.copy()
    df["cluster"] = [names[i] for i in raw]
    pca = PCA(n_components=3).fit(space)
    df[["pca1", "pca2", "pca3"]] = pca.transform(space)
    return df, z, pca.explained_variance_ratio_, pca.components_


@st.cache_data
def scan_k(X):
    rows = []
    for k in range(2, 13):
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        rows.append({"k": k, "inertia": model.inertia_,
                     "silhouette": silhouette_score(X, model.labels_)})
    return pd.DataFrame(rows)


@st.cache_data
def compare_methods(X, z, _returns, sectors, k, version):
    returns = _returns
    km = kmeans_labels(X, k)
    km9 = kmeans_labels(z, k)
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    corr = returns[sectors.index].corr().to_numpy()
    dist = np.sqrt(np.clip(0.5 * (1 - corr), 0, None))
    np.fill_diagonal(dist, 0)
    tree = linkage(squareform(dist, checks=False), method="complete")
    by_corr = fcluster(tree, t=k, criterion="maxclust")
    rows = []
    for name, labels, data, metric in [
        ("k-means on co-movement (used)", km, X, "euclidean"),
        ("k-means on the 9 risk measures (first try)", km9, z, "euclidean"),
        ("Hierarchical (Ward) on co-movement", ward, X, "euclidean"),
        ("Hierarchical on return correlation", by_corr, dist, "precomputed"),
    ]:
        rows.append({
            "method": name,
            "groups": len(np.unique(labels)),
            "largest group": int(pd.Series(labels).value_counts().max()),
            "silhouette": silhouette_score(data, labels, metric=metric),
            "match with sectors (ARI)": adjusted_rand_score(sectors, labels),
        })
    return pd.DataFrame(rows)


@st.cache_data
def period_clusters(_returns, sectors, k, version):
    returns = _returns
    labels = {}
    for name, (start, end) in PERIODS.items():
        window = returns.loc[start:end, list(sectors.index) + [MARKET]]
        space, _ = comovement_space(window, list(sectors.index))
        labels[name] = kmeans_labels(space.to_numpy(), k)
    return pd.DataFrame(labels, index=sectors.index)


# ---------------------------------------------------------------- helpers
# ---------------------------------------------------------------- plain-English notes above each chart
HELP = {
    # Overview
    "Risk against return, one dot per company": "Each dot is a company. Right = more risky. Up = grew more.",
    "Where each sector's companies landed": "Each bar is an industry. Colours show which group its companies joined.",
    "Which sectors the companies come from": "How many companies are in each industry.",
    "Inside each group (click a box to zoom)": "Big boxes are groups. Small boxes show their industries.",
    "Inside each sector (click to zoom)": "Inside ring = industries. Outside ring = their groups.",
    "The market over the study period (100 invested in the S&P 500)": "How 100 in the whole market grew. The drop in 2020 is COVID.",
    # Data pipeline
    "From the two data sources to the behaviour groups": "How the data flows, from left to right.",
    "Companies surviving the cleaning": "Companies we started with, and companies we kept.",
    "Extreme values clipped, by measure": "How many very extreme values we fixed.",
    "Value of 100 invested at the start": "This company's price against the whole market.",
    "Daily change (return)": "How much the price went up or down each day.",
    "Distance from the average company, in standard deviations": "0 = normal. Right = above normal. Left = below normal.",
    "Distance to each group's centre (shortest wins)": "The company joins the group with the shortest bar.",
    "Before clipping": "Taller bar = more companies, before fixing extreme values.",
    "After clipping": "The same, after fixing extreme values.",
    "Before standardising: very different scales": "Before: every measure has a different size.",
    "After standardising: one shared scale": "After: every measure has the same size.",
    "PCA: how much information each drawing axis keeps": "How much information each axis keeps.",
    # Explore data
    "How companies are spread": "Taller bar = more companies at that level.",
    "Compared by sector": "One box per industry. Further right = higher.",
    "Shape of the spread in each sector": "Wider = more companies have that value.",
    "Sector fingerprints": "Red = above normal. Blue = below normal.",
    "Four measures against each other": "Each dot is a company. Compare two measures at once.",
    "Which measures move together": "Red = go up together. Blue = opposite.",
    # Clusters
    "Red = above the average company, blue = below": "What each group is like. Red = high, blue = low.",
    "Size of each group": "How many companies are in each group.",
    "Return and volatility by group": "Growth and risk of each group.",
    # Company explorer
    "Value of 100 invested: the company, its closest three twins and the market": "The company and its most similar companies. Similar lines = similar behaviour.",
    "Behaviour shape: company against its twins": "Same shape = they behave alike.",
    "How far below its earlier peak": "How far the price fell from its highest point.",
    "Percentile among all companies": "Longer bar = higher than most companies.",
    # Crash test
    "2020, day by day: value of 100 invested on 1 January": "How each group did in 2020. The shaded part is the crash.",
    "Median change during the crash": "How much each group fell in the crash.",
    "Did bumpier companies fall further?": "Riskier companies usually fell more.",
    "How big were the falls?": "Taller bar = more companies fell by that much.",
    "Eight worst and eight best": "Companies that fell the most, and the least.",
    # Model evaluation
    "Elbow plot": "Look for the bend. After it, more groups don't help much.",
    "Silhouette score": "Higher = groups are more clearly separate.",
    "Silhouette of every company (below 0 = may sit in the wrong group)": "Below 0 = the company may be in the wrong group.",
    "Match with official sectors": "Higher = groups match the industries better.",
    "Which sectors behave most alike (dendrogram)": "Industries joined earlier behave more alike.",
    "Companies in each group and sector": "Darker = more companies.",
    "Agreement between periods (1 = same groups)": "1 = groups stayed the same. 0 = they changed.",
    "Match with sectors in each period": "How well groups matched industries each year.",
    # Model lab
    "How sure the model is": "The red bar is the model's answer.",
    "Votes from the neighbours": "Similar companies vote. The red bar wins.",
    "The input: correlation with each sector's average daily moves": "Which industry this company moves with most.",
    "Price path: the company against the predicted sector": "This company against its predicted industry.",
    "Where the input sits among all companies (map of the 9 measures)": "The star is your company. Circles are its neighbours.",
    "Distance to each group centre (shortest wins)": "The shortest bar is the chosen group.",
    "Accuracy on each of the 5 test folds": "5 tests on new companies. Green line = 80% target.",
    "Overfitting check: seen vs unseen companies": "Only the 'unseen' score is the real score.",
    "Precision, recall and F1 for every sector": "Higher bars = the model is better for that industry.",
    "Confusion matrix: each row shows where a true sector's companies were predicted": "The diagonal line = correct answers.",
    "Tuning k-NN: test accuracy for each number of neighbours": "The highest point is the best setting.",
    "All models on the same test (5-fold cross-validation)": "Taller bars = better models.",
    "Model shapes (top four)": "Bigger shape = better model.",
    # Risk forecast
    "Forecast against what really happened in 2025": "Dots near the white line = good forecasts.",
    "Forecast errors": "Bars near 0 = small mistakes.",
    "All forecasting models (R²)": "Taller bar = better forecast.",
    "All forecasting models (MSE)": "Shorter bar = smaller mistakes.",
    "What the model learned: weight of each measure": "Red = raises future risk. Blue = lowers it.",
    # Team
    "Pipeline steps 1 to 10, by team member": "Who did each step.",
    "Dashboard pages built by each member": "Who built each page.",
}
PREFIX_HELP = {"Sectors inside": "The industries in this group."}


def explain(text):
    if text:
        st.markdown(f'<div class="explain"><span>ⓘ</span>{rich(text)}</div>', unsafe_allow_html=True)


def help_for(fig):
    title = fig.layout.title.text if fig.layout.title and fig.layout.title.text else ""
    if title in HELP:
        return HELP[title]
    return next((t for p, t in PREFIX_HELP.items() if title.startswith(p)), "")


def show(fig, height=420, note=None, **margin):
    explain(help_for(fig) if note is None else note)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10) | margin)
    st.plotly_chart(fig, width="stretch", theme=None)


def takeaway(text):
    st.markdown(f'<div class="callout">💡 {rich(text)}</div>', unsafe_allow_html=True)


def colours(values):
    return {v: PALETTE[i % len(PALETTE)] for i, v in enumerate(sorted(values))}


def company_name(df, ticker):
    return f"{ticker} - {df.loc[ticker, 'name']}"


def growth_of_100(returns, columns, start=None, end=None):
    return 100 * (1 + returns.loc[start:end, columns]).cumprod()


# ---------------------------------------------------------------- pages
def page_overview(df, z, returns, k, space):
    ari = adjusted_rand_score(df["sector"], df["cluster"])
    sil = silhouette_score(space.loc[df.index], df["cluster"])
    name = "Logistic regression (co-movement)"
    best = scores(df["sector"], run_evaluation(name, 5, "distance", 11, comovement(returns, tuple(df.index), DATA_VERSION),
                                               df["sector"], DATA_VERSION)[0])["Accuracy"]
    st.markdown(f"""
    <div class="hero">
      <div class="hero-logo">{logo_html(120)}</div>
      <span class="eyebrow"><span class="dot"></span>Intro to Data Science · Unsupervised learning project</span>
      <div class="hero-title">Which companies<br>behave like each other?</div>
      <div class="hero-sub">{len(df)} S&amp;P 500 companies are grouped by <b>how their share prices behaved</b>
      from 2019 to 2025 (which companies move together), without telling the computer their industry. Then we test whether the groups match
      official sectors, and how well a model can name a company's sector from how its price moves.</div>
      <div class="pills"><span>📈 Yahoo Finance prices</span><span>🌐 Wikipedia sectors</span>
      <span>🧮 9 behaviour measures</span><span>🔵 k-means · PCA · k-NN · logistic regression · SVM</span><span>📈 linear regression forecast</span><span>🧪 5-fold cross-validation</span></div>
    </div>""", unsafe_allow_html=True)
    kpis([
        ("Companies", f"{len(df)}", "after cleaning"),
        ("Trading days", f"{len(returns):,}", f"{returns.index.min():%b %Y} to {returns.index.max():%b %Y}"),
        ("Silhouette score", f"{sil:.2f}", "-1 to 1, higher = better separated", (sil + 1) / 2),
        ("Match with sectors (ARI)", f"{ari:.2f}", "0 = random, 1 = identical", max(ari, 0)),
        ("Best model accuracy", f"{best:.1%}", "logistic regression on unseen companies", best),
    ])
    section("Who did what")
    team_layout()

    first_try = adjusted_rand_score(df["sector"], kmeans_labels(z.to_numpy(), k))   # same k, 9 measures
    match = "weak" if ari < 0.2 else "moderate" if ari < 0.6 else "strong"
    overlap = "overlap a lot" if sil < 0.25 else "are fairly distinct" if sil < 0.5 else "are well separated"
    takeaway(f"**Main finding:** grouping companies by how they move together (without seeing sectors) "
             f"matches the official sectors **{match}ly** (ARI {ari:.2f}), and the groups {overlap}. "
             f"Our first try, grouping by the 9 risk measures, only reached ARI {first_try:.2f}.")

    section(f"The {k} behaviour groups")
    colour = colours(df["cluster"].unique())
    groups = sorted(df["cluster"].unique())
    for start in range(0, len(groups), 3):
        for column, group in zip(st.columns(3), groups[start:start + 3]):
            members = df[df["cluster"] == group]
            top = members["sector"].value_counts().head(3)
            with column.container(border=True):
                st.markdown(f"**{group}**")
                st.caption(f"{len(members)} companies")
                st.markdown(
                    f'<div class="mini"><div><div class="l">Return</div><div class="v">{members["ann_return"].mean():.0%}</div></div>'
                    f'<div><div class="l">Volatility</div><div class="v">{members["ann_vol"].mean():.0%}</div></div>'
                    f'<div><div class="l">Beta</div><div class="v">{members["beta"].mean():.2f}</div></div></div>',
                    unsafe_allow_html=True)
                st.write("Mostly: " + ", ".join(f"{s} ({n})" for s, n in top.items()))

    a, b = st.columns([3, 2])
    with a:
        fig = px.scatter(df, x="ann_vol", y="ann_return", color="cluster",
                         color_discrete_map=colour, hover_name="name",
                         labels=LABEL, title="Risk against return, one dot per company")
        fig.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%",
                          legend=dict(orientation="h", y=-0.2, title=""))
        show(fig, 520)
    with b:
        sizes = df.groupby(["sector", "cluster"]).size().reset_index(name="companies")
        fig = px.bar(sizes, y="sector", x="companies", color="cluster",
                     color_discrete_map=colour, orientation="h",
                     title="Where each sector's companies landed")
        fig.update_layout(showlegend=False, yaxis_title="")
        show(fig, 520)


    section("The bigger picture")
    a, b = st.columns(2)
    with a:
        counts = df["sector"].value_counts()
        fig = px.pie(names=counts.index, values=counts.values, hole=0.55,
                     title="Which sectors the companies come from")
        show(fig, 460)
    with b:
        fig = px.treemap(df.assign(one=1), path=["cluster", "sector"], values="one",
                         color="cluster", color_discrete_map=colour,
                         title="Inside each group (click a box to zoom)")
        show(fig, 460)
    fig = px.sunburst(df.assign(one=1), path=["sector", "cluster"], values="one",
                      title="Inside each sector (click to zoom)")
    show(fig, 600)
    market = growth_of_100(returns, [MARKET])[MARKET]
    fig = px.area(x=market.index, y=market.values, title="The market over the study period (100 invested in the S&P 500)")
    fig.update_traces(line_color="#e0455e", fillcolor="rgba(163,36,59,0.35)")
    fig.update_layout(xaxis_title="", yaxis_title="")
    show(fig, 360)


def flow_chart(record, df):
    """Sankey picture: from the two sources to the final behaviour groups."""
    listed = record["companies_listed"] if record else len(df)
    kept = len(df)
    groups = df["cluster"].value_counts().sort_index()
    labels = ["Wikipedia", "Yahoo Finance", f"{listed} companies", f"{kept} cleaned",
              f"{listed - kept} removed", "co-movement"] + [f"{g[:3]} ({n})" for g, n in groups.items()]
    links = [(0, 2, listed / 2), (1, 2, listed / 2), (2, 3, kept),
             (2, 4, max(listed - kept, 0.1)), (3, 5, kept)]
    links += [(5, 6 + i, n) for i, n in enumerate(groups)]
    node_colours = [MAROON] * 6 + [PALETTE[i % len(PALETTE)] for i in range(len(groups))]
    fig = go.Figure(go.Sankey(
        node=dict(label=labels, pad=18, thickness=16, color=node_colours),
        link=dict(source=[s for s, _, _ in links], target=[t for _, t, _ in links],
                  value=[v for _, _, v in links], color="rgba(163,36,59,0.45)")))
    fig.update_layout(title="From the two data sources to the behaviour groups", font_size=13)
    return fig


def page_pipeline(df, z, returns, record, k):
    page_header("⚙️", "Data pipeline: what happens in the backend", "Every number in this app comes from these steps. The labels show which Python file does the work.", owner="mahad")
    if os.path.exists("assets/pipeline.mp4"):
        section("Watch: the whole pipeline in under 2 minutes 🔊")
        left, right = st.columns([3, 1])
        with left:
            st.video("assets/pipeline.mp4")
        with right:
            st.markdown("**In the video**")
            for i, step in enumerate(["Collect the data", "Clean the data", "Prices become daily returns",
                                      "Nine behaviour measures", "Standardise: one shared scale",
                                      "k-means: who moves together?", "Co-movement: which sector?",
                                      "The models name the sector", "Honest testing: cross-validation",
                                      "Forecasting 2025 risk", "The 11 methods we used"]):
                st.markdown(f"`{i + 1:02d}` {step}")
            st.caption("Narrated, with captions. Made from this project's real data and results.")
    section("Where the data comes from")
    a, b, c = st.columns(3)
    with a.container(border=True):
        st.markdown("**🌐 Wikipedia**")
        st.write("The S&P 500 table: ticker, company name and official sector.")
        st.link_button("Open source", "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
    with b.container(border=True):
        st.markdown("**📈 Yahoo Finance**")
        st.write("Daily adjusted closing prices and volume, 2019-2025, via the `yfinance` library.")
        st.link_button("Open source", "https://finance.yahoo.com")
    with c.container(border=True):
        st.markdown("**💾 Saved files**")
        st.write("Downloaded once into the `data` folder. The app reads these files and downloads nothing.")
    show(flow_chart(record, df), 500, r=30, b=30)
    steps = [
        ("Collect", "Company list from Wikipedia, daily prices from Yahoo Finance", "build_data.py"),
        ("Clean", "Drop short histories, fill gaps, fix ticker names", "build_data.py"),
        ("Returns", "Turn each day's price into a % change", "build_data.py"),
        ("Measures", "Squeeze ~1,750 days into 9 numbers per company", "features.py"),
        ("Standardise", "Put every measure on the same scale", "app.py"),
        ("Model", "k-means groups (co-movement); k-NN, SVM and logistic regression name the sector", "app.py / models.py"),
        ("Forecast", "Linear regression forecasts each company's 2025 risk", "models.py"),
        ("Evaluate", "Silhouette, ARI, accuracy, precision, recall, F1", "app.py / models.py"),
    ]
    step_owner = ["mahad", "mahad", "mahad", "abdullah", "abdullah", "shaheer", "shaheer", "mahad"]
    cards = "".join(
        f'<div class="step" style="animation-delay:{i * 80}ms; border-color:{TEAM[o]["colour"]}">'
        f'<div class="n" style="color:{TEAM[o]["colour"]}">{i + 1:02d}</div>'
        f'<div class="h">{rich(h)}</div><div class="d">{rich(d)}</div><code>{rich(f)}</code>'
        f'<div style="margin-top:8px;font-size:.74rem;font-weight:700;color:{TEAM[o]["colour"]}">'
        f'{html.escape(TEAM[o]["short"])}</div></div>'
        for i, ((h, d, f), o) in enumerate(zip(steps, step_owner)))
    st.markdown(f'<div class="steps">{cards}</div>', unsafe_allow_html=True)

    if record:
        cards = st.columns(4)
        cards[0].metric("Companies on the list", record["companies_listed"], border=True)
        cards[1].metric("Companies kept", record["companies_kept"],
                        delta=record["companies_kept"] - record["companies_listed"], border=True)
        cards[2].metric("Missing prices filled", f"{record['gaps_filled']:,}", border=True)
        cards[3].metric("Trading days", f"{record['trading_days']:,}", border=True)
        st.caption(f"Data last built on {record['built_on']}.")
        a, b = st.columns(2)
        with a:
            fig = go.Figure(go.Funnel(
                y=["On the S&P 500 list", "Enough price history"],
                x=[record["companies_listed"], record["companies_kept"]],
                marker_color=[MAROON, "#e0455e"], textinfo="value+percent initial"))
            fig.update_layout(title="Companies surviving the cleaning")
            show(fig, 320)
        with b:
            clipped = pd.Series(record["clipped"]).rename(index=LABEL).sort_values()
            fig = px.bar(x=clipped.values, y=clipped.index, orientation="h",
                         title="Extreme values clipped, by measure")
            fig.update_layout(xaxis_title="values changed", yaxis_title="")
            show(fig, 320)
    else:
        st.warning("The processing record is missing. Run `build_data.py` once to create it.")

    with st.expander("Step 1 - Collect: raw closing prices from Yahoo Finance", expanded=True):
        st.write("The company list and sectors come from Wikipedia; prices come from Yahoo Finance.")
        if os.path.exists("data/sample_prices.csv"):
            st.dataframe(pd.read_csv("data/sample_prices.csv", index_col=0), width="stretch")
            st.caption("The first rows for a few companies. ^GSPC is the S&P 500 index.")
        st.code('data = yf.download(tickers + ["^GSPC"], start=START, end=END, auto_adjust=True)',
                language="python")

    with st.expander("Step 2 - Clean: remove short histories and fill gaps"):
        st.write("A company needs prices on at least 95% of days. Remaining gaps take the previous day's price.")
        if record and record["dropped"]:
            st.write(f"**{len(record['dropped'])} companies removed:**")
            st.dataframe(pd.DataFrame(record["dropped"]), width="stretch", hide_index=True)
        st.code("prices = prices.dropna(axis=1, thresh=int(0.95 * len(prices)))\n"
                "prices = prices.ffill().dropna(axis=1)", language="python")

    section("Follow one company through steps 3 to 6")
    default = list(df.index).index("AAPL") if "AAPL" in df.index else 0
    ticker = st.selectbox("Company", df.index, index=default,
                          format_func=lambda t: company_name(df, t))

    st.markdown("#### Step 3 - Turn prices into daily returns")
    a, b = st.columns(2)
    with a:
        growth = growth_of_100(returns, [ticker, MARKET]).rename(columns={MARKET: "S&P 500"})
        fig = px.line(growth, title="Value of 100 invested at the start")
        fig.update_layout(legend_title="", xaxis_title="", yaxis_title="")
        show(fig, 340)
    with b:
        fig = px.line(returns[ticker], title="Daily change (return)")
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="", yaxis_tickformat=".0%")
        show(fig, 340)

    st.markdown("#### Step 4 - Squeeze all those days into nine measures")
    st.write("The most extreme 1% of values on each side are then pulled back to the limit.")
    rows = []
    for key, (label, fmt, meaning) in MEASURES.items():
        rows.append({"measure": label, "this company": fmt.format(df.loc[ticker, key]),
                     "typical company (median)": fmt.format(df[key].median()),
                     "how it is calculated": meaning})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    if record:
        st.caption(f"Values clipped across all companies: {sum(record['clipped'].values())}.")

    st.markdown("#### Step 5 - Standardise, so every measure has the same scale")
    scores = z.loc[ticker].rename(index=LABEL)
    fig = px.bar(x=scores.values, y=scores.index, orientation="h", color=scores.values,
                 color_continuous_scale=DIVERGE, color_continuous_midpoint=0,
                 title="Distance from the average company, in standard deviations")
    fig.update_layout(coloraxis_showscale=False, xaxis_title="", yaxis_title="")
    show(fig, 380)

    st.markdown("#### Step 6 - Put it in the nearest group")
    st.write("Groups are made from each company's **co-movement**: its daily moves with the market removed, "
             "squeezed into 10 patterns by PCA. Companies that move together end up in the same group. "
             "The sectors are never shown to k-means.")
    space = company_space(returns, tuple(df.index), DATA_VERSION)[0].loc[df.index]
    centres = space.groupby(df["cluster"]).mean()
    distance = np.sqrt(((centres - space.loc[ticker]) ** 2).sum(axis=1)).sort_values()
    fig = px.bar(x=distance.values, y=distance.index, orientation="h",
                 title="Distance to each group's centre (shortest wins)")
    fig.update_layout(xaxis_title="", yaxis_title="", yaxis_autorange="reversed")
    show(fig, 90 + 40 * k)
    takeaway(f"**{df.loc[ticker, 'name']}** belongs to **{df.loc[ticker, 'cluster']}**. "
             f"Its official sector is {df.loc[ticker, 'sector']}.")
    st.divider()
    section("What each transformation does to all companies")
    before = return_features(returns)
    feat = st.selectbox("Measure to inspect", RETURN_FEATURES, index=6, format_func=LABEL.get)
    a, b = st.columns(2)
    for column, values, title in [(a, before[feat], "Before clipping"), (b, df[feat], "After clipping")]:
        fig = px.histogram(x=values, nbins=50, title=title)
        fig.update_layout(xaxis_title=LABEL[feat], yaxis_title="companies")
        with column:
            show(fig, 340)
    a, b = st.columns(2)
    for column, table, title in [(a, df[FEATURES], "Before standardising: very different scales"),
                                 (b, z, "After standardising: one shared scale")]:
        long = table.rename(columns=LABEL).melt(var_name="measure", value_name="value")
        fig = px.box(long, x="value", y="measure", title=title)
        fig.update_layout(yaxis_title="", xaxis_title="")
        with column:
            show(fig, 440)
    share = PCA().fit(space).explained_variance_ratio_      # the same space the cluster map is drawn from
    fig = go.Figure()
    axes = [f"Axis {i + 1}" for i in range(len(share))]
    fig.add_bar(x=axes, y=share, name="each axis", marker_color=MAROON)
    fig.add_scatter(x=axes, y=share.cumsum(), name="running total", line_color="#f2b950")
    fig.update_layout(title="PCA: how much information each drawing axis keeps", yaxis_tickformat=".0%")
    show(fig, 360)
    st.write("Step 7, checking how good the groups are, is on the **Model evaluation** page.")


def page_explore(df, z, returns):
    page_header("🔎", "Explore the data", "Exploratory data analysis: how the nine measures are spread and how they relate.", owner="abdullah")
    feat = st.selectbox("Measure", FEATURES, index=1, format_func=LABEL.get)
    a, b = st.columns(2)
    with a:
        fig = px.histogram(df, x=feat, nbins=40, labels=LABEL, title="How companies are spread")
        fig.add_vline(x=df[feat].median(), line_dash="dash", annotation_text="median")
        show(fig)
    with b:
        order = df.groupby("sector")[feat].median().sort_values().index
        fig = px.box(df, y="sector", x=feat, labels=LABEL, title="Compared by sector",
                     category_orders={"sector": list(order)[::-1]})
        fig.update_layout(yaxis_title="")
        show(fig)
    st.write("**Top and bottom five companies**")
    a, b = st.columns(2)
    for column, title, part in [(a, "Highest", df.nlargest(5, feat)), (b, "Lowest", df.nsmallest(5, feat))]:
        column.caption(title)
        column.dataframe(part[["name", "sector", feat]].rename(columns=LABEL), width="stretch")
    a, b = st.columns(2)
    with a:
        fig = px.violin(df, y="sector", x=feat, color="sector", box=True, labels=LABEL,
                        title="Shape of the spread in each sector")
        fig.update_layout(showlegend=False, yaxis_title="")
        show(fig, 560)
    with b:
        means = z.groupby(df["sector"]).mean().rename(columns=LABEL)
        show(px.imshow(means.round(1), text_auto=True, aspect="auto", color_continuous_scale=DIVERGE,
                       color_continuous_midpoint=0, title="Sector fingerprints"), 560)
    fig = px.scatter_matrix(df, dimensions=["ann_return", "ann_vol", "beta", "max_drawdown"],
                            color="sector", hover_name="name", labels=LABEL,
                            title="Four measures against each other")
    fig.update_traces(diagonal_visible=False, marker_size=3)
    show(fig, 720)
    corr = df[FEATURES].corr().rename(index=LABEL, columns=LABEL).round(2)
    show(px.imshow(corr, text_auto=True, zmin=-1, zmax=1, color_continuous_scale=DIVERGE,
                   title="Which measures move together"), 600)
    takeaway("Red pairs rise together, blue pairs move in opposite directions.")
    with st.expander("Summary statistics and full table"):
        st.dataframe(df[FEATURES].describe().T.rename(index=LABEL).round(3), width="stretch")
        table = df[["name", "sector"] + FEATURES].rename(columns=LABEL)
        st.dataframe(table, width="stretch")
        st.download_button("Download table (CSV)", table.to_csv(), "stocktwins_measures.csv")


def page_clusters(df, z, share, components):
    page_header("🧬", "Cluster map and profiles", "k-means groups (made from co-movement) drawn with PCA, and what makes each group different.", owner="abdullah")
    colour = colours(df["cluster"].unique())
    left, middle, right = st.columns([1, 1, 2])
    view = left.radio("View", ["2D", "3D"], horizontal=True)
    by = middle.radio("Colour by", ["cluster", "sector"], horizontal=True)
    pick = right.selectbox("Highlight a company", [None] + sorted(df.index),
                           format_func=lambda t: "None" if t is None else company_name(df, t))
    palette = colour if by == "cluster" else colours(df["sector"].unique())
    axes = {"pca1": "Axis 1", "pca2": "Axis 2", "pca3": "Axis 3"}
    common = dict(color=by, color_discrete_map=palette, hover_name="name", labels=axes,
                  hover_data={"sector": True, "cluster": True, "pca1": False, "pca2": False},
                  category_orders={by: sorted(df[by].unique())})
    if view == "2D":
        fig = px.scatter(df, x="pca1", y="pca2", **common)
        if pick:
            fig.add_trace(go.Scatter(
                x=[df.loc[pick, "pca1"]], y=[df.loc[pick, "pca2"]], mode="markers+text",
                text=[pick], textposition="top center", name=pick,
                marker=dict(size=18, symbol="star", color="#ffffff")))
        show(fig, 600, note="Each dot is a company. Close dots behave alike.")
        kept = share[:2].sum()
    else:
        fig = px.scatter_3d(df, x="pca1", y="pca2", z="pca3", **common)
        fig.update_traces(marker_size=4)
        if pick:
            fig.add_trace(go.Scatter3d(
                x=[df.loc[pick, "pca1"]], y=[df.loc[pick, "pca2"]], z=[df.loc[pick, "pca3"]],
                mode="markers+text", text=[pick], name=pick,
                marker=dict(size=9, symbol="diamond", color="#ffffff")))
        show(fig, 650, note="Same map in 3D. Drag to turn it.")
        kept = share[:3].sum()
    st.caption(f"PCA squeezes the 10 co-movement patterns into {view[0]} axes, keeping {kept:.0%} of their variation. "
               "Closer dots move more alike.")

    section("What makes each group different")
    means = z.groupby(df["cluster"]).mean().rename(columns=LABEL)
    show(px.imshow(means.round(2), text_auto=True, aspect="auto", color_continuous_scale=DIVERGE,
                   color_continuous_midpoint=0,
                   title="Red = above the average company, blue = below"), 430)
    chosen = st.multiselect("Compare group shapes", list(means.index), default=list(means.index[[0, -1]]))
    fig = go.Figure()
    for group in chosen:
        values = means.loc[group].tolist()
        fig.add_trace(go.Scatterpolar(r=values + values[:1], theta=list(means.columns) + [means.columns[0]],
                                      fill="toself", name=group, line_color=colour[group]))
    fig.update_layout(legend=dict(orientation="h", y=-0.2))
    show(fig, 560, note="Each shape is a group. Further out = higher.", t=50, b=80)
    codes = {g: i for i, g in enumerate(sorted(df["cluster"].unique()))}
    columns = ["ann_return", "ann_vol", "beta", "market_corr", "max_drawdown", "log_volume"]
    steps = []
    for g, i in codes.items():
        steps += [[i / len(codes), colour[g]], [(i + 1) / len(codes), colour[g]]]
    fig = go.Figure(go.Parcoords(
        line=dict(color=df["cluster"].map(codes), colorscale=steps,
                  cmin=-0.5, cmax=len(codes) - 0.5),
        dimensions=[dict(label=LABEL[c].split(" (")[0], values=df[c]) for c in columns]))
    st.markdown("**Every company as a line across six measures** (colour = group)")
    show(fig, 500, note="Each line is a company. Colour = its group.", l=70, r=70, t=70, b=30)
    with st.expander("Which sectors are inside each group"):
        st.dataframe(pd.crosstab(df["cluster"], df["sector"]), width="stretch")

    sizes = df["cluster"].value_counts().sort_index()
    a, b = st.columns(2)
    with a:
        show(px.pie(names=sizes.index, values=sizes.values, color=sizes.index,
                    color_discrete_map=colour, hole=0.5, title="Size of each group"), 420)
    with b:
        long = df.melt(id_vars="cluster", value_vars=["ann_return", "ann_vol"],
                       var_name="measure", value_name="value")
        long["measure"] = long["measure"].map(LABEL)
        long["group"] = long["cluster"].str[:3]
        fig = px.box(long, x="group", y="value", color="measure", title="Return and volatility by group",
                     category_orders={"group": sorted(long["group"].unique())})
        fig.update_layout(yaxis_tickformat=".0%", xaxis_title="", yaxis_title="", legend_title="")
        show(fig, 420)

    section("Companies in a group")
    group = st.selectbox("Group", sorted(df["cluster"].unique()))
    st.dataframe(df[df["cluster"] == group][["name", "sector", "ann_return", "ann_vol", "beta"]]
                 .rename(columns=LABEL), width="stretch")


def page_company(df, z, returns):
    page_header("👯", "Find a company's behaviour twins", "Nearest neighbours in the nine-measure space.", owner="shaheer")
    default = list(df.index).index("AAPL") if "AAPL" in df.index else 0
    a, b = st.columns([3, 1])
    ticker = a.selectbox("Company", df.index, index=default,
                         format_func=lambda t: company_name(df, t))
    n = b.slider("Number of twins", 3, 10, 5)
    row = df.loc[ticker]
    st.markdown(f"### {row['name']}")
    st.write(f"Sector: **{row['sector']}** · Group: **{row['cluster']}**")
    cards = st.columns(4)
    for column, key in zip(cards, ["ann_return", "ann_vol", "beta", "max_drawdown"]):
        label, fmt, _ = MEASURES[key]
        column.metric(label, fmt.format(row[key]), border=True)

    nn = NearestNeighbors(n_neighbors=n + 1).fit(z)
    distance, index = nn.kneighbors(z.loc[[ticker]])
    keep = [(d, df.index[i]) for d, i in zip(distance[0], index[0]) if df.index[i] != ticker][:n]
    twins = [t for _, t in keep]

    growth = growth_of_100(returns, [ticker] + twins[:3] + [MARKET]).rename(columns={MARKET: "S&P 500"})
    fig = px.line(growth, title="Value of 100 invested: the company, its closest three twins and the market")
    fig.update_traces(line_width=1.2)
    fig.update_traces(line_width=3, selector=dict(name=ticker))
    fig.update_layout(legend_title="", xaxis_title="", yaxis_title="")
    show(fig, 430)

    explain("90% = higher than 90% of companies.")
    gauges = st.columns(3)
    for column, key in zip(gauges, ["ann_return", "ann_vol", "beta"]):
        value = float(df[key].rank(pct=True).loc[ticker] * 100)
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=value, number={"suffix": "%"},
            title={"text": f"{LABEL[key].split(' (')[0]}: percentile"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#e0455e"},
                   "bgcolor": "#2a0d14"}))
        with column:
            show(fig, 280, note="", l=40, r=40, t=80)
    fig = go.Figure()
    names = [LABEL[f] for f in FEATURES]
    for label, values, line in [(ticker, z.loc[ticker], "#e0455e"),
                                ("average of its twins", z.loc[twins].mean(), "#f2b950")]:
        values = values.tolist()
        fig.add_trace(go.Scatterpolar(r=values + values[:1], theta=names + names[:1],
                                      fill="toself", name=label, line_color=line))
    fig.update_layout(title="Behaviour shape: company against its twins")
    show(fig, 540, t=90, b=60)
    prices = growth_of_100(returns, [ticker, MARKET]).rename(columns={MARKET: "S&P 500"})
    fig = px.line(prices / prices.cummax() - 1, title="How far below its earlier peak")
    fig.update_layout(yaxis_tickformat=".0%", legend_title="", xaxis_title="", yaxis_title="")
    show(fig, 340)

    ranks = df[FEATURES].rank(pct=True).loc[ticker].rename(index=LABEL) * 100
    a, b = st.columns(2)
    with a:
        fig = px.bar(x=ranks.values, y=ranks.index, orientation="h", range_x=[0, 100],
                     title="Percentile among all companies")
        fig.update_layout(xaxis_title="higher than this % of companies", yaxis_title="")
        show(fig, 400)
    with b:
        st.write("**Closest twins** (smaller distance = more alike)")
        result = df.loc[twins, ["name", "sector", "cluster"]].copy()
        result["distance"] = [round(float(d), 2) for d, _ in keep]
        st.dataframe(result, width="stretch")
        same = (df.loc[twins, "sector"] == row["sector"]).sum()
        takeaway(f"{same} of {len(twins)} twins are in the same official sector.")


def page_crash(df, returns):
    page_header("📉", "2020 crash stress test", "How companies performed from 20 February to 23 March 2020.", owner="abdullah")
    market = (1 + returns.loc[CRASH[0]:CRASH[1], MARKET]).prod() - 1
    medians = df.groupby("sector")["crash_return"].median().sort_values()
    cards = st.columns(3)
    cards[0].metric("S&P 500 index", f"{market:.0%}", border=True)
    cards[1].metric(f"Hardest hit: {medians.index[0]}", f"{medians.iloc[0]:.0%}", border=True)
    cards[2].metric(f"Most resilient: {medians.index[-1]}", f"{medians.iloc[-1]:.0%}", border=True)

    window = returns.loc["2020-01-02":"2020-12-31", df.index]
    by = st.radio("Group by", ["sector", "cluster"], horizontal=True)
    # Average growth of each company in the group (equal money in every company).
    paths = (100 * (1 + window).cumprod()).T.groupby(df[by]).mean().T
    fig = px.line(paths, title="2020, day by day: value of 100 invested on 1 January")
    fig.add_vrect(x0=CRASH[0], x1=CRASH[1], fillcolor="#a3243b", opacity=0.3, line_width=0,
                  annotation_text="crash")
    fig.update_layout(legend_title="", xaxis_title="", yaxis_title="")
    show(fig, 480)
    a, b = st.columns(2)
    with a:
        med = df.groupby(by)["crash_return"].median().sort_values()
        fig = px.bar(x=med.values, y=med.index, orientation="h", title="Median change during the crash")
        fig.update_layout(xaxis_tickformat=".0%", xaxis_title="", yaxis_title="")
        show(fig)
    with b:
        fig = px.scatter(df, x="ann_vol", y="crash_return", color=by, hover_name="name",
                         trendline="ols", trendline_scope="overall", labels=LABEL | {"crash_return": "Crash change"},
                         title="Did bumpier companies fall further?")
        fig.update_layout(showlegend=False, xaxis_tickformat=".0%", yaxis_tickformat=".0%")
        show(fig)
    a, b = st.columns(2)
    with a:
        fig = px.histogram(df, x="crash_return", nbins=45, title="How big were the falls?")
        fig.update_layout(xaxis_tickformat=".0%", xaxis_title="change during the crash", yaxis_title="companies")
        show(fig)
    with b:
        extremes = pd.concat([df.nsmallest(8, "crash_return"), df.nlargest(8, "crash_return")])
        extremes = extremes.sort_values("crash_return")
        fig = px.bar(extremes, x="crash_return", y="name", orientation="h", color="crash_return",
                     color_continuous_scale=DIVERGE[::-1], color_continuous_midpoint=0,
                     title="Eight worst and eight best")
        fig.update_layout(xaxis_tickformat=".0%", coloraxis_showscale=False, xaxis_title="", yaxis_title="")
        show(fig)
    st.caption("The groups use 2019-2025 data, which includes the crash, so this describes the past. "
               "It does not test prediction.")


def page_evaluation(df, z, returns, k, space):
    page_header("📐", "Model evaluation", "How good are the groups? Elbow, silhouette, method comparison and stability.", owner="mahad")
    sections = ["Choosing k", "Compare methods", "Match with sectors", "Stability over time"]
    view = st.segmented_control("Section", sections, default=sections[0], key="eval_view",
                                label_visibility="collapsed") or sections[0]
    if view == sections[0]:
        space = space.loc[df.index]
        scan = scan_k(space.to_numpy())
        best = int(scan.loc[scan["silhouette"].idxmax(), "k"])
        a, b = st.columns(2)
        for column, y, title in [(a, "inertia", "Elbow plot"), (b, "silhouette", "Silhouette score")]:
            fig = px.line(scan, x="k", y=y, markers=True, title=title)
            fig.add_vline(x=k, line_dash="dash", annotation_text="your k")
            with column:
                show(fig)
        takeaway(f"Silhouette is highest at **k = {best}**. You are using k = {k}. More groups give "
                 "more detail but less clean separation.")
        values = pd.DataFrame({"group": df["cluster"].str[:3], "silhouette": silhouette_samples(space, df["cluster"])})
        values = values.sort_values(["group", "silhouette"]).reset_index(drop=True)
        fig = px.bar(values, x=values.index, y="silhouette", color="group",
                     title="Silhouette of every company (below 0 = may sit in the wrong group)")
        fig.update_layout(bargap=0, xaxis_title="companies", yaxis_title="")
        show(fig, 380)
    if view == sections[1]:
        result = compare_methods(space.loc[df.index].to_numpy(), z.to_numpy(), returns, df["sector"], k, DATA_VERSION)
        fig = px.bar(result, x="method", y="match with sectors (ARI)", title="Match with official sectors")
        fig.update_layout(xaxis_title="")
        show(fig, 360)
        st.dataframe(result.round(3), width="stretch", hide_index=True)
        st.caption("Each silhouette is measured in its own space, so compare silhouettes with care. "
                   "The big jump in ARI shows why we group by co-movement instead of the 9 risk measures.")
        averages = space.loc[df.index].groupby(df["sector"]).mean()
        tree = ff.create_dendrogram(averages.to_numpy(), labels=list(averages.index), orientation="left",
                                    linkagefun=lambda d: linkage(d, method="ward"))
        tree.update_layout(title="Which sectors behave most alike (dendrogram)", width=None)
        show(tree, 500)
    if view == sections[2]:
        table = pd.crosstab(df["cluster"], df["sector"])
        show(px.imshow(table, text_auto=True, aspect="auto", color_continuous_scale=HEAT,
                       title="Companies in each group and sector"), 450)
        st.metric("Purity", f"{table.max(axis=1).sum() / len(df):.1%}",
                  help="Share of companies belonging to their group's biggest sector.")
        usual = table.idxmax(axis=0)
        misfits = df[df["cluster"] != df["sector"].map(usual)]
        with st.expander(f"Misfits: {len(misfits)} companies outside their sector's usual group"):
            st.dataframe(misfits[["name", "sector", "cluster"]].sort_values("sector"), width="stretch")
    if view == sections[3]:
        st.write("Groups are rebuilt separately for each period, using each period's co-movement.")
        periods = period_clusters(returns, df["sector"], k, DATA_VERSION)
        names = list(periods.columns)
        agreement = pd.DataFrame(
            [[adjusted_rand_score(periods[a], periods[b]) for b in names] for a in names],
            index=names, columns=names)
        a, b = st.columns(2)
        with a:
            show(px.imshow(agreement.round(2), text_auto=True, color_continuous_scale=HEAT,
                           zmin=0, zmax=1, title="Agreement between periods (1 = same groups)"))
        with b:
            match = [adjusted_rand_score(df["sector"], periods[p]) for p in names]
            fig = px.bar(x=names, y=match, title="Match with sectors in each period")
            fig.update_layout(xaxis_title="", yaxis_title="ARI")
            show(fig)
        low = agreement.to_numpy()[np.triu_indices(len(names), 1)]
        takeaway(f"Agreement between periods ranges from {low.min():.2f} to {low.max():.2f}.")



# ---------------------------------------------------------------- model lab
MODEL_INFO = {
    "Logistic regression (co-movement)": "Learns how strongly each sector's daily moves pull on a company, then picks the most likely sector.",
    "SVM (co-movement)": "Draws the best boundaries between sectors in the co-movement space (support vector machine).",
    "Gradient boosting (co-movement)": "Builds many small decision trees, each one fixing the mistakes of the last.",
    "k-NN (co-movement)": "Finds the companies whose daily ups and downs look most alike (cosine similarity) and lets them vote.",
    "k-NN (9 measures)": "Finds the companies with the most similar 9 behaviour measures and lets them vote.",
    "Random forest (co-movement)": "500 decision trees on the co-movement numbers, each voting on the sector (small sectors weighted up).",
    "k-means (co-movement)": "Unsupervised groups made from co-movement; each group is then named after its most common sector.",
    "Baseline": "Always guesses the biggest sector. A real model must beat this.",
}
SHORT = {"Logistic regression (co-movement)": "Logistic regression", "SVM (co-movement)": "SVM",
         "Gradient boosting (co-movement)": "Gradient boosting", "k-NN (co-movement)": "k-NN (co-movement)",
         "k-NN (9 measures)": "k-NN (9 measures)", "Random forest (co-movement)": "Random forest",
         "k-means (co-movement)": "k-means", "Baseline": "Baseline"}


@st.cache_data
def comovement(_returns, tickers, version):
    """One row per company: its market-adjusted daily returns."""
    returns = _returns
    return residual_returns(returns, list(tickers)).T


def model_input(name, features, moves):
    return moves if uses_comovement(name) else features[FEATURES]


@st.cache_data
def run_evaluation(name, n_neighbors, weights, n_clusters, _X, sectors, version):
    X = _X
    model = build_model(name, n_neighbors, weights, n_clusters)
    return cross_validate_model(model, X, sectors)


@st.cache_data
def knn_curve(name, _X, sectors, weights, version):
    X = _X
    rows = []
    for n in range(1, 42, 2):
        predictions, _, _ = cross_validate_model(build_model(name, n, weights), X, sectors)
        rows.append({"neighbours": n, "accuracy": scores(sectors, predictions)["Accuracy"]})
    return pd.DataFrame(rows)


@st.cache_resource
def fitted_kmeans(features, k):
    scaler = StandardScaler().fit(features[FEATURES])
    model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(scaler.transform(features[FEATURES]))
    pca = PCA(n_components=2).fit(scaler.transform(features[FEATURES]))
    return scaler, model, pca


def lab_map(df, scaler, pca, point, highlight=(), colour_by="sector"):
    xy = pca.transform(scaler.transform(df[FEATURES]))
    palette = colours(df[colour_by].unique())
    fig = px.scatter(x=xy[:, 0], y=xy[:, 1], color=df[colour_by], hover_name=df["name"],
                     color_discrete_map=palette, opacity=0.35, labels={"x": "Axis 1", "y": "Axis 2", "color": ""})
    if len(highlight):
        pos = [df.index.get_loc(t) for t in highlight]
        fig.add_trace(go.Scatter(x=xy[pos, 0], y=xy[pos, 1], mode="markers", name="neighbours",
                                 hovertext=df["name"].iloc[pos],
                                 marker=dict(size=13, color="rgba(0,0,0,0)", line=dict(color="#ffffff", width=2))))
    p = pca.transform(scaler.transform(pd.DataFrame([point])[FEATURES]))
    fig.add_trace(go.Scatter(x=p[:, 0], y=p[:, 1], mode="markers", name="your input",
                             marker=dict(size=24, symbol="star", color="#ffffff", line=dict(color="#e0455e", width=2))))
    fig.update_layout(title="Where the input sits among all companies (map of the 9 measures)",
                      legend=dict(orientation="h", y=-0.18, title=""))
    return fig


def result_card(label, value, detail):
    st.markdown(f'<div class="result"><div class="l">{rich(label)}</div><div class="v">{rich(value)}</div>'
                f'<div class="s">{detail}</div></div>', unsafe_allow_html=True)


def votes_chart(votes, guess, title):
    votes = votes.sort_values()
    fig = px.bar(x=votes.values, y=votes.index, orientation="h", text_auto=".0%", title=title)
    fig.update_traces(marker_color=[("#e0455e" if s == guess else "#5a1a28") for s in votes.index])
    fig.update_layout(xaxis_tickformat=".0%", xaxis_title="", yaxis_title="")
    return fig


def verdict(features, ticker, guess):
    truth = features.loc[ticker, "sector"]
    mark = '<span class="ok">✓ correct</span>' if truth == guess else '<span class="no">✗ wrong</span>'
    return f"<br>Actual sector of {html.escape(features.loc[ticker, 'name'])}: <b>{html.escape(truth)}</b> {mark}"


PREDICT_MODELS = {
    "Logistic regression · sector from co-movement (best)": "Logistic regression (co-movement)",
    "k-NN · sector from co-movement": "k-NN (co-movement)",
    "k-NN · sector from the 9 measures": "k-NN (9 measures)",
    "k-means · group from co-movement": "k-means (co-movement)",
}


def lab_predict(df, features, moves, returns, k):
    a, b = st.columns(2)
    label = a.radio("1 · Choose a model", list(PREDICT_MODELS))
    name = PREDICT_MODELS[label]
    if uses_comovement(name):
        b.radio("2 · Choose the input", ["An existing company"])
        b.caption("Co-movement models need a real company's daily price history, so you can't design one.")
        source = "An existing company"
    else:
        source = b.radio("2 · Choose the input", ["An existing company", "Design your own company"])
    with st.form("predict"):
        st.markdown("**3 · Set the input, then run the model**")
        ticker = None
        if source == "An existing company":
            default = list(features.index).index("XOM") if "XOM" in features.index else 0
            ticker = st.selectbox("Company", features.index, index=default,
                                  format_func=lambda t: company_name(features, t))
            values = features.loc[ticker, FEATURES].astype(float)
        else:
            columns = st.columns(3)
            chosen = {}
            for i, f in enumerate(FEATURES):
                lo, hi = float(features[f].min()), float(features[f].max())
                chosen[f] = columns[i % 3].slider(LABEL[f], lo, hi, float(features[f].median()),
                                                  step=(hi - lo) / 200, format="%.3f")
            values = pd.Series(chosen)
        n = st.slider("Neighbours to consult (k-NN only)", 3, 25, 5)
        ran = st.form_submit_button("▶  Run the model", width="stretch")
    if ran:
        st.session_state["lab_ran"] = True
    if not st.session_state.get("lab_ran"):
        st.caption("Press **Run the model** to see the prediction.")
        return

    st.caption("When you test an existing company, it is left out of the training data, "
               "so the model cannot simply look up the answer." if name != "k-means (co-movement)" else
               "k-means groups every company, including this one.")
    scaler, kmeans, pca = fitted_kmeans(features, k)

    if name == "k-means (co-movement)":
        space = company_space(returns, tuple(features.index), DATA_VERSION)[0].loc[df.index]
        group = df.loc[ticker, "cluster"]
        centres = space.groupby(df["cluster"]).mean()
        distance = np.sqrt(((centres - space.loc[ticker]) ** 2).sum(axis=1)).sort_values()
        members = df[df["cluster"] == group]
        top = members["sector"].value_counts()
        detail = (f"Closest group centre, at distance {distance.iloc[0]:.2f}.<br>"
                  f"{len(members)} companies in this group, mostly {html.escape(top.index[0])} ({top.iloc[0]}). "
                  f"This company's real sector: {html.escape(df.loc[ticker, 'sector'])}.")
        left, right = st.columns([2, 3])
        with left:
            result_card("k-means assigned group", group, detail)
            fig = px.bar(x=distance.values, y=distance.index, orientation="h",
                         title="Distance to each group centre (shortest wins)")
            fig.update_traces(marker_color=["#e0455e"] + ["#5a1a28"] * (len(distance) - 1))
            fig.update_layout(xaxis_title="", yaxis_title="", yaxis_autorange="reversed")
            show(fig, 90 + 34 * k)
        with right:
            show(px.pie(names=top.index, values=top.values, hole=0.55, title=f"Sectors inside {group}"), 420)
        return

    if uses_comovement(name):
        train = moves.drop(index=ticker)
        model = build_model(name, n).fit(train, features.loc[train.index, "sector"])
        sample = moves.loc[[ticker]]
        guess = model.predict(sample)[0]
        votes = pd.Series(model.predict_proba(sample)[0], index=model.classes_)
        profile = pd.Series(model[0].transform(sample)[0], index=model[0].sectors_)
        what = "probability" if name.startswith("Logistic") else f"share of the {n} neighbours' votes"
        detail = f"{votes.max():.0%} {what} for this sector." + verdict(features, ticker, guess)
        left, right = st.columns([2, 3])
        with left:
            result_card(f"{SHORT[name]} predicted sector", guess, detail)
            show(votes_chart(votes, guess, "How sure the model is"), 400)
        with right:
            fig = px.bar(x=profile.sort_values().values, y=profile.sort_values().index, orientation="h",
                         text_auto=".2f", title="The input: correlation with each sector's average daily moves")
            fig.update_traces(marker_color=[("#e0455e" if s == guess else "#7d1a2e") for s in profile.sort_values().index])
            fig.update_layout(xaxis_title="correlation (market effect removed)", yaxis_title="")
            show(fig, 400)
            st.caption("Formula: residual return = return − β × market return; then Pearson correlation "
                       "with each sector's average residual return.")
        if name.startswith("k-NN"):
            _, idx = model[-1].kneighbors(model[0].transform(sample))
            neighbours = features.loc[train.index[idx[0]], ["name", "sector"]]
            st.markdown("**The neighbours that voted** (most similar daily movements)")
            st.dataframe(neighbours, width="stretch")
        a, b = st.columns(2)
        with a:
            peers = features[(features["sector"] == guess) & (features.index != ticker)].index[:40]
            avg = 100 * (1 + returns[peers].mean(axis=1)).cumprod()
            mine = 100 * (1 + returns[ticker]).cumprod()
            fig = go.Figure()
            fig.add_scatter(x=mine.index, y=mine.values, name=ticker, line=dict(color="#ffffff", width=2))
            fig.add_scatter(x=avg.index, y=avg.values, name=f"{guess} average", line=dict(color="#e0455e"))
            fig.update_layout(title="Price path: the company against the predicted sector", legend=dict(orientation="h", y=-0.15))
            show(fig, 380)
        with b:
            show(lab_map(features, scaler, pca, values), 380)
        return

    if name == "k-NN (9 measures)":
        train = features.drop(index=ticker) if ticker else features
        knn = build_model(name, n).fit(train[FEATURES], train["sector"])
        sample = pd.DataFrame([values])[FEATURES]
        guess = knn.predict(sample)[0]
        votes = pd.Series(knn.predict_proba(sample)[0], index=knn.classes_)
        _, idx = knn[-1].kneighbors(knn[0].transform(sample))
        neighbours = train.iloc[idx[0]]
        detail = f"{votes.max():.0%} of the {n} neighbours' votes are for this sector."
        if ticker:
            detail += verdict(features, ticker, guess)
        left, right = st.columns([2, 3])
        with left:
            result_card("k-NN predicted sector", guess, detail)
            show(votes_chart(votes, guess, "Votes from the neighbours"), 380)
        with right:
            show(lab_map(features, scaler, pca, values, neighbours.index), 560)
        st.markdown("**The neighbours that voted**")
        st.dataframe(neighbours[["name", "sector"]], width="stretch")
        return



def lab_accuracy(features, moves):
    st.write("Each company is predicted by a model that **never saw it** (5-fold cross-validation), "
             "so these are honest test scores, not training scores.")
    a, b, c, d = st.columns(4)
    name = a.selectbox("Model", MODELS)
    is_knn = name.startswith("k-NN")
    n = b.slider("Neighbours (k-NN)", 1, 41, 5, step=2, disabled=not is_knn)
    weights = c.radio("Neighbour votes (k-NN)", ["distance", "uniform"], horizontal=True, disabled=not is_knn)
    clusters = d.slider("Groups (k-means)", 2, 30, 11, disabled=not name.startswith("k-means"))
    st.caption(MODEL_INFO[name])

    y = features["sector"]
    X = model_input(name, features, moves)
    predictions, folds, train_accuracy = run_evaluation(name, n, weights, clusters, X, y, DATA_VERSION)
    result = scores(y, predictions)
    baseline = scores(y, run_evaluation("Baseline", 1, "uniform", 2, features[FEATURES], y, DATA_VERSION)[0])["Accuracy"]
    passed = result["Accuracy"] >= 0.8
    kpis([
        ("Accuracy", f"{result['Accuracy']:.1%}", ("✅ above the 80% target" if passed else "below the 80% target")
         + f" · {result['Accuracy'] / baseline:.1f}x baseline", result["Accuracy"]),
        ("Precision (macro)", f"{result['Precision (macro)']:.1%}", "when it says X, how often X is right",
         result["Precision (macro)"]),
        ("Recall (macro)", f"{result['Recall (macro)']:.1%}", "of all real X, how many it finds", result["Recall (macro)"]),
        ("F1 score (macro)", f"{result['F1 score (macro)']:.1%}", "balance of precision and recall",
         result["F1 score (macro)"]),
        ("Balanced accuracy", f"{result['Balanced accuracy']:.1%}", f"random guessing ≈ {1 / y.nunique():.0%}",
         result["Balanced accuracy"]),
    ])

    left, right = st.columns(2)
    with left:
        fig = px.bar(x=[f"Fold {i + 1}" for i in range(len(folds))], y=folds, text_auto=".0%",
                     title="Accuracy on each of the 5 test folds")
        fig.add_hline(y=np.mean(folds), line_dash="dash", line_color="#f2b950",
                      annotation_text=f"mean {np.mean(folds):.1%}")
        fig.add_hline(y=0.8, line_dash="dot", line_color="#8fd36b", annotation_text="80% target",
                      annotation_position="bottom right")
        fig.update_traces(marker_color="#a3243b")
        fig.update_layout(yaxis_tickformat=".0%", xaxis_title="", yaxis_title="", yaxis_range=[0, 1])
        show(fig, 380)
    with right:
        fig = px.bar(x=["Training data (seen)", "Test data (unseen)", "Baseline"],
                     y=[train_accuracy, result["Accuracy"], baseline], text_auto=".0%",
                     title="Overfitting check: seen vs unseen companies")
        fig.update_traces(marker_color=["#5a1a28", "#e0455e", "#9aa5b1"])
        fig.update_layout(yaxis_tickformat=".0%", xaxis_title="", yaxis_title="", yaxis_range=[0, 1.05])
        show(fig, 380)
    if train_accuracy - result["Accuracy"] > 0.15:
        takeaway(f"Training accuracy is {train_accuracy:.0%} but test accuracy is {result['Accuracy']:.0%}: "
                 "the model partly **memorises** the training companies. Only the test score counts.")

    table = per_sector(y, predictions)
    long = table.reset_index(names="sector").melt(id_vars="sector", value_vars=["precision", "recall", "f1"],
                                                  var_name="score", value_name="value")
    fig = px.bar(long, x="sector", y="value", color="score", barmode="group",
                 title="Precision, recall and F1 for every sector",
                 color_discrete_map={"precision": "#e0455e", "recall": "#f2b950", "f1": "#ffffff"})
    fig.update_layout(yaxis_tickformat=".0%", xaxis_title="", yaxis_title="", legend_title="")
    show(fig, 420)

    labels = sorted(y.unique())
    matrix = pd.DataFrame(confusion_matrix(y, predictions, labels=labels), index=labels, columns=labels)
    share = matrix.div(matrix.sum(axis=1), axis=0)
    fig = px.imshow(share, text_auto=".0%", aspect="auto", color_continuous_scale=HEAT,
                    labels=dict(x="predicted sector", y="true sector", color="share"),
                    title="Confusion matrix: each row shows where a true sector's companies were predicted")
    fig.update_traces(customdata=matrix.to_numpy(),
                      hovertemplate="true %{y}<br>predicted %{x}<br>%{customdata} companies (%{z:.0%})<extra></extra>")
    show(fig, 560)

    if is_knn:
        curve = knn_curve(name, X, y, weights, DATA_VERSION)
        fig = px.line(curve, x="neighbours", y="accuracy", markers=True,
                      title="Tuning k-NN: test accuracy for each number of neighbours")
        fig.add_vline(x=n, line_dash="dash", annotation_text="your choice")
        fig.add_hline(y=0.8, line_dash="dot", line_color="#8fd36b", annotation_text="80% target")
        fig.update_layout(yaxis_tickformat=".0%")
        show(fig, 360)
        best = curve.loc[curve["accuracy"].idxmax()]
        takeaway(f"The best number of neighbours here is **{int(best['neighbours'])}** "
                 f"({best['accuracy']:.1%}). Too few neighbours copies noise; too many blurs the sectors.")
    if name.startswith("k-means"):
        takeaway("k-means is **unsupervised**: it never sees sectors while grouping. These scores only show how "
                 "well its groups line up with sectors once each group is named after its most common sector. "
                 "It is used to discover behaviour groups, not to predict sectors.")

    with st.expander("Full report table"):
        st.dataframe(table.style.format({"precision": "{:.1%}", "recall": "{:.1%}", "f1": "{:.1%}"}),
                     width="stretch")
        st.dataframe(pd.Series(result, name="score").to_frame().style.format("{:.1%}"), width="stretch")
    with st.expander("What these numbers mean (for the viva)"):
        st.markdown(
            "- **Accuracy:** share of companies whose sector was guessed correctly.\n"
            "- **Precision:** of the companies the model called *Energy*, how many really were Energy.\n"
            "- **Recall:** of the real Energy companies, how many the model found.\n"
            "- **F1:** one number combining precision and recall.\n"
            "- **Macro** averages give every sector equal weight; **weighted** averages favour big sectors.\n"
            "- **Balanced accuracy** is the average recall, so small sectors count as much as big ones.\n"
            f"- With {y.nunique()} sectors, random guessing gets about {1 / y.nunique():.0%}; always guessing the "
            f"biggest sector gets {baseline:.0%}.\n"
            "- **Why co-movement works:** companies in the same industry react to the same news on the same "
            "days, so their daily ups and downs line up even when their overall risk differs.\n"
            "- **No cheating:** sector averages are built only from training companies, and a company is never "
            "part of its own sector's average. With shuffled sector labels the accuracy drops to about 15%."
        )


def lab_compare(features, moves):
    y = features["sector"]
    rows = []
    for name in MODELS:
        predictions, folds, train = run_evaluation(name, 5, "distance", 11, model_input(name, features, moves), y, DATA_VERSION)
        result = scores(y, predictions)
        rows.append({"model": SHORT[name], "Accuracy": result["Accuracy"], "Precision": result["Precision (macro)"],
                     "Recall": result["Recall (macro)"], "F1": result["F1 score (macro)"],
                     "Spread across folds": float(np.std(folds)), "Training accuracy": train})
    board = pd.DataFrame(rows).sort_values("Accuracy", ascending=False)
    winner = board.iloc[0]
    medals = ["🥇", "🥈", "🥉", "4", "5", "6", "7", "8"]
    kpis([(f"{medals[i]} {r['model']}", f"{r['Accuracy']:.1%}", f"F1 {r['F1']:.1%}", r["Accuracy"])
          for i, (_, r) in enumerate(board.iterrows())])
    long = board.melt(id_vars="model", value_vars=["Accuracy", "Precision", "Recall", "F1"],
                      var_name="score", value_name="value")
    fig = px.bar(long, x="model", y="value", color="score", barmode="group", text_auto=".0%",
                 title="All models on the same test (5-fold cross-validation)",
                 color_discrete_map={"Accuracy": "#e0455e", "Precision": "#f2b950", "Recall": "#4fc3c8",
                                     "F1": "#ffffff"})
    fig.add_hline(y=0.8, line_dash="dot", line_color="#8fd36b", annotation_text="80% target")
    fig.update_layout(yaxis_tickformat=".0%", xaxis_title="", yaxis_title="", legend_title="")
    show(fig, 460)
    fig = go.Figure()
    for i, (_, r) in enumerate(board.head(4).iterrows()):
        values = [r["Accuracy"], r["Precision"], r["Recall"], r["F1"], r["Accuracy"]]
        fig.add_trace(go.Scatterpolar(r=values, theta=["Accuracy", "Precision", "Recall", "F1", "Accuracy"],
                                      fill="toself", name=r["model"], line_color=PALETTE[i], opacity=0.75))
    fig.update_layout(title="Model shapes (top four)", polar=dict(radialaxis=dict(tickformat=".0%", range=[0, 1])))
    show(fig, 460)
    st.dataframe(board.set_index("model").style.format("{:.1%}"), width="stretch")
    takeaway(f"**{winner['model']}** scores best, at **{winner['Accuracy']:.1%}** accuracy on unseen companies. "
             "Daily co-movement identifies a sector far better than the 9 summary measures do.")
    st.caption("Settings: k-NN with 5 neighbours and distance-weighted votes (cosine similarity for co-movement); "
               "SVM with a linear kernel; gradient boosting with 200 trees; k-means with 11 groups; "
               "random forest with 500 trees, balanced across sectors.")


def page_lab(df, features, returns, k):
    page_header("🧪", "Model lab", "Run the models yourself, and see exactly how accurate they are.", owner="shaheer")
    moves = comovement(returns, tuple(features.index), DATA_VERSION)
    sections = ["▶  Run a prediction", "📏  Accuracy report", "🏆  Compare models"]
    view = st.segmented_control("Section", sections, default=sections[0], key="lab_view",
                                label_visibility="collapsed") or sections[0]
    if view == sections[0]:
        lab_predict(df, features, moves, returns, k)
    elif view == sections[1]:
        lab_accuracy(features, moves)
    else:
        lab_compare(features, moves)


# ---------------------------------------------------------------- risk forecast (regression)
PAST, FUTURE = ("2019-01-01", "2024-12-31"), ("2025-01-01", "2025-12-31")
REG_INFO = {
    "Linear regression": "Adds up the 14 inputs (8 past measures + recent risk, beta and volume), each with its own weight, to forecast 2025 risk.",
    "Ridge regression": "Linear regression that keeps the weights small, to avoid overfitting.",
    "Random forest regressor": "300 decision trees; the forecast is their average.",
    "Naive guess (risk of the last 6 months)": "Simply guesses that 2025 risk equals the risk of the last 6 months of 2024 (the strongest simple guess).",
    "Baseline (average risk)": "Guesses the average risk for every company. A real model must beat this.",
}


@st.cache_data
def risk_data(_returns, _features, tickers, version):
    """Behaviour from 2019-2024 (inputs) and the real risk in 2025 (answer to predict)."""
    past = _returns.loc[PAST[0]:PAST[1], list(tickers) + [MARKET]]
    X = return_features(past)[RETURN_FEATURES]
    market = _returns.loc["2024-01-01":"2024-12-31", MARKET]
    X["vol_2023"] = recent_volatility(_returns, tickers, "2023-01-01", "2023-12-31")
    X["vol_2024"] = recent_volatility(_returns, tickers, "2024-01-01", "2024-12-31")       # last year's risk
    X["vol_last_3m"] = recent_volatility(_returns, tickers, "2024-10-01", "2024-12-31")
    X["beta_2024"] = _returns.loc["2024-01-01":"2024-12-31", list(tickers)].apply(lambda s: s.cov(market)) / market.var()
    X["log_volume"] = _features.loc[list(tickers), "log_volume"]
    X["vol_last_6m"] = recent_volatility(_returns, tickers, "2024-07-01", "2024-12-31")    # most recent risk (keep last)
    X = clip_outliers(X, list(X.columns))
    y = (_returns.loc[FUTURE[0]:FUTURE[1], list(tickers)].std() * np.sqrt(252)).rename("risk_2025")
    return X, y


@st.cache_data
def run_regression(name, _X, y, version):
    return cross_validate_regression(name, _X, y)


def page_forecast(df, returns):
    page_header("📈", "Risk forecast (regression)",
                "Can a company's past behaviour forecast how risky it will be next year?", owner="shaheer")
    X, y = risk_data(returns, df, tuple(df.index), DATA_VERSION)
    days = len(returns.loc[FUTURE[0]:FUTURE[1]])
    st.write(f"**Inputs:** 8 behaviour measures from **2019-2024**, plus recent risk (volatility in **2023**, **2024**, and the **last 6 and 3 months of 2024**), "
             f"**beta in 2024** and **trading volume**. **Answer to predict:** each company's real "
             f"volatility in **2025** ({days} trading days the model never sees while learning). "
             "Each company is predicted by a model trained on the other companies (5-fold cross-validation).")
    name = st.selectbox("Model", REG_MODELS)
    st.caption(REG_INFO[name])
    predictions, train_r2 = run_regression(name, X, y, DATA_VERSION)
    result = regression_scores(y, predictions)
    naive = regression_scores(y, run_regression(REG_MODELS[3], X, y, DATA_VERSION)[0])
    kpis([
        ("R² (explained)", f"{result['R²']:.2f}", "1 = perfect, 0 = no better than average", max(result["R²"], 0)),
        ("MSE", f"{result['MSE']:.4f}", "average squared error (lower = better)"),
        ("RMSE", f"{result['RMSE']:.1%}", "typical error in volatility points"),
        ("MAE", f"{result['MAE']:.1%}", "average size of the error"),
        ("Beats the simple guess?", "Yes" if result["R²"] > naive["R²"] else "No",
         f"naive guess R² = {naive['R²']:.2f}"),
    ])

    frame = pd.DataFrame({"name": df["name"], "sector": df["sector"], "actual": y, "forecast": predictions})
    left, right = st.columns(2)
    with left:
        fig = px.scatter(frame, x="actual", y="forecast", color="sector", hover_name="name",
                         labels={"actual": "real 2025 risk", "forecast": "forecast"},
                         title="Forecast against what really happened in 2025")
        lo, hi = float(min(y.min(), predictions.min())), float(max(y.max(), predictions.max()))
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="perfect forecast",
                                 line=dict(color="#ffffff", dash="dash")))
        fig.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%", showlegend=False)
        show(fig, 460)
    with right:
        errors = frame["actual"] - frame["forecast"]
        fig = px.histogram(errors, nbins=40, title="Forecast errors")
        fig.add_vline(x=0, line_dash="dash", line_color="#ffffff")
        fig.update_traces(marker_color="#a3243b")
        fig.update_layout(xaxis_tickformat=".0%", xaxis_title="real minus forecast", yaxis_title="companies",
                          showlegend=False)
        show(fig, 460)

    rows = []
    for model in REG_MODELS:
        p, _ = run_regression(model, X, y, DATA_VERSION)
        rows.append({"model": model} | regression_scores(y, p))
    board = pd.DataFrame(rows)
    left, right = st.columns(2)
    with left:
        fig = px.bar(board, x="model", y="R²", text_auto=".2f", title="All forecasting models (R²)")
        fig.update_traces(marker_color=["#e0455e" if m == name else "#5a1a28" for m in board["model"]])
        fig.update_layout(xaxis_title="", yaxis_title="")
        show(fig, 400)
    with right:
        fig = px.bar(board, x="model", y="MSE", text_auto=".4f", title="All forecasting models (MSE)")
        fig.update_traces(marker_color=["#e0455e" if m == name else "#5a1a28" for m in board["model"]])
        fig.update_layout(xaxis_title="", yaxis_title="")
        show(fig, 400)

    if name in ("Linear regression", "Ridge regression"):
        model = build_regressor(name).fit(X, y)
        names = [LABEL[c] for c in RETURN_FEATURES] + ["Volatility in 2023", "Volatility in 2024", "Volatility, last 3 months of 2024",
                                                         "Beta in 2024", "Trading volume (log)", "Volatility, last 6 months of 2024"]
        weights = pd.Series(model[-1].coef_, index=names).sort_values()
        fig = px.bar(x=weights.values, y=weights.index, orientation="h", text_auto=".3f",
                     title="What the model learned: weight of each measure")
        fig.update_traces(marker_color=["#e0455e" if v > 0 else "#7fb6ff" for v in weights.values])
        fig.update_layout(xaxis_title="effect on 2025 risk (per 1 standard deviation)", yaxis_title="")
        show(fig, 420)
        st.caption("Formula: risk 2025 = b₀ + b₁ × measure₁ + b₂ × measure₂ + … + b₁₄ × measure₁₄ "
                   "(measures standardised first).")

    section("Check one company")
    default = list(df.index).index("AAPL") if "AAPL" in df.index else 0
    ticker = st.selectbox("Company", df.index, index=default, format_func=lambda t: company_name(df, t),
                          key="forecast_company")
    past_risk = float(X.loc[ticker, "ann_vol"])
    kpis([("2019-2024 risk", f"{past_risk:.1%}", "what it was before"),
          ("Forecast for 2025", f"{frame.loc[ticker, 'forecast']:.1%}", name),
          ("Real 2025 risk", f"{frame.loc[ticker, 'actual']:.1%}",
           f"error {frame.loc[ticker, 'actual'] - frame.loc[ticker, 'forecast']:+.1%}")])
    with st.expander("Biggest surprises (largest forecast errors)"):
        frame["error"] = frame["actual"] - frame["forecast"]
        worst = frame.reindex(frame["error"].abs().sort_values(ascending=False).index).head(10)
        st.dataframe(worst[["name", "sector", "forecast", "actual", "error"]].style.format(
            {"forecast": "{:.1%}", "actual": "{:.1%}", "error": "{:+.1%}"}), width="stretch")
    if train_r2:
        st.caption(f"R² on the companies it learned from: {train_r2:.2f}. On unseen companies: {result['R²']:.2f}.")


# ---------------------------------------------------------------- team page
def page_team():
    page_header("👥", "The team", "Who built which part of StockTwins.", owner="mahad")
    team_layout()

    section("Who owns each step of the pipeline")
    steps = ["Collect", "Clean", "Returns", "9 measures", "Standardise", "k-means",
             "Co-movement", "Classifiers", "Forecast", "Accuracy"]
    fig = go.Figure()
    for key, m in TEAM.items():
        label = f'{m["name"]}<br>({m["role"]})'
        fig.add_bar(y=[label] * len(m["steps"]), x=[0.9] * len(m["steps"]), base=[n - 0.45 for n in m["steps"]],
                    orientation="h", marker_color=m["colour"], text=[steps[n - 1] for n in m["steps"]],
                    textposition="inside", insidetextanchor="middle", textfont=dict(color="#14070b", size=13),
                    hoverinfo="text", name=m["name"])
    fig.update_layout(title="Pipeline steps 1 to 10, by team member", showlegend=False, barmode="overlay",
                      xaxis=dict(tickvals=list(range(1, 11)), ticktext=[f"{i}" for i in range(1, 11)], title="step"),
                      yaxis=dict(autorange="reversed", title=""))
    show(fig, 340, l=40)

    left, right = st.columns(2)
    with left:
        pages = pd.Series(PAGE_OWNER).map(lambda k: TEAM[k]["name"]).value_counts()
        fig = px.pie(names=pages.index, values=pages.values, hole=0.55, title="Dashboard pages built by each member",
                     color=pages.index, color_discrete_map={m["name"]: m["colour"] for m in TEAM.values()})
        show(fig, 380)
    with right:
        st.markdown("**Dashboard pages**")
        st.dataframe(pd.DataFrame([{"page": p, "built by": f'{TEAM[k]["name"]} ({TEAM[k]["role"]})'}
                                   for p, k in PAGE_OWNER.items()]), hide_index=True, width="stretch")


# ---------------------------------------------------------------- app
if not (os.path.exists("data/features.csv") and os.path.exists("data/returns.csv.gz")):
    st.error("Data files are missing. Run `python build_data.py` first.")
    st.stop()

features, returns = load_data()
DATA_VERSION = "|".join(str(os.path.getmtime(f"data/{f}")) for f in ("features.csv", "returns.csv.gz"))

st.markdown(CSS, unsafe_allow_html=True)
st.sidebar.markdown(f'<div class="brand">{logo_html(42)}<div><div class="name">StockTwins</div>'
                    '<div class="tag">Behaviour analytics</div></div></div>', unsafe_allow_html=True)
PAGES = {"🏠  Overview": "Overview", "⚙️  Data pipeline": "Data pipeline", "🔎  Explore data": "Explore data",
         "🧬  Clusters": "Clusters", "👯  Company explorer": "Company explorer", "📉  Crash test": "Crash test",
         "📐  Model evaluation": "Model evaluation", "🧪  Model lab": "Model lab",
         "📈  Risk forecast": "Risk forecast", "👥  Team": "Team"}
page = PAGES[st.sidebar.radio("Go to", list(PAGES), label_visibility="collapsed")]
st.sidebar.divider()
k = st.sidebar.slider("Number of groups (k)", 2, 15, 11)
st.sidebar.caption("Groups are numbered from calmest (C01) to bumpiest.")
st.sidebar.caption("Data analysis only. Not a trading signal or financial advice.")

space = company_space(returns, tuple(features.index), DATA_VERSION)[0]
df, z, share, components = cluster_companies(features, space, k, DATA_VERSION)

if page == "Overview":
    page_overview(df, z, returns, k, space)
elif page == "Data pipeline":
    page_pipeline(df, z, returns, load_record(), k)
elif page == "Explore data":
    page_explore(df, z, returns)
elif page == "Clusters":
    page_clusters(df, z, share, components)
elif page == "Company explorer":
    page_company(df, z, returns)
elif page == "Crash test":
    page_crash(df, returns)
elif page == "Model evaluation":
    page_evaluation(df, z, returns, k, space)
elif page == "Model lab":
    page_lab(df, features, returns, k)
elif page == "Risk forecast":
    page_forecast(df, returns)
else:
    page_team()

st.markdown('<div class="footer">StockTwins · Intro to Data Science project · Muhammad Mahad Mahmood (Group Leader), '
            'Shaheer Ahmed (ML Engineer), Abdullah Tahir (Insights Analyst) · Data: Yahoo Finance and Wikipedia · '
            'Data analysis only, not financial advice</div>', unsafe_allow_html=True)
