from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import helpers


# ============================================================
# FILES AND CONSTANTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FORECAST_FILE = PROJECT_ROOT / "reports" / "tables" / "forecast_next_month.csv"
COMPARISON_FILE = PROJECT_ROOT / "reports" / "tables" / "final_per_market_comparison.csv"
CLEAN_DATA_FILE = PROJECT_ROOT / "data" / "interim" / "tomato_clean.csv"

MODEL_COLUMNS = {
    "Hybrid": "hybrid",
    "RF standard": "rf_standard",
    "RF residual": "rf_residual",
    "Linear Regression": "linear_regression",
    "Naive": "naive_last_month",
}

UP, DOWN, FLAT = "#E05A5A", "#2DA879", "#929292"
DIRECTION_COLORS = {"Price increase": UP, "Price decrease": DOWN, "No change": FLAT}


# ============================================================
# STYLING
# ============================================================

st.markdown(
    """
<style>
.block-container{max-width:1320px;padding-top:1.4rem;padding-bottom:2.5rem;}
.hero{border-radius:18px;padding:1.6rem 1.9rem 1.4rem;margin-bottom:.6rem;border:1px solid rgba(128,128,128,.22);background:radial-gradient(circle at 92% 10%,rgba(228,119,105,.26),transparent 42%),radial-gradient(circle at 8% 100%,rgba(32,168,154,.20),transparent 45%),linear-gradient(135deg,rgba(79,143,232,.14),rgba(152,112,213,.10));}
.hero-kicker{font-size:2.15rem;font-weight:850;letter-spacing:.045em;text-transform:uppercase;color:#E47769;line-height:1.12;margin-bottom:.55rem;}
.hero-title{font-size:1.28rem;font-weight:650;line-height:1.35;margin-bottom:.45rem;}
@media (max-width: 640px){.hero-kicker{font-size:1.55rem;}.hero-title{font-size:1.08rem;}}
.hero-copy{font-size:.98rem;line-height:1.55;opacity:.82;max-width:780px;margin-bottom:.9rem;}
.chip-row{display:flex;flex-wrap:wrap;gap:.5rem;}
.chip{display:inline-flex;align-items:center;gap:.4rem;font-size:.8rem;font-weight:600;padding:.3rem .75rem;border-radius:999px;background:rgba(128,128,128,.12);border:1px solid rgba(128,128,128,.25);}
.chip .dot{width:8px;height:8px;border-radius:50%;}
.sec{display:flex;align-items:center;gap:.6rem;margin:1.4rem 0 .15rem;}
.sec-bar{width:5px;height:1.35rem;border-radius:4px;}
.sec-title{font-size:1.3rem;font-weight:750;margin:0;}
.sec-note{opacity:.68;font-size:.9rem;margin:0 0 .7rem;}
.stat{background:rgba(128,128,128,.06);border:1px solid rgba(128,128,128,.2);border-top:3px solid var(--tone);border-radius:14px;padding:.85rem 1rem;margin-bottom:.4rem;}
.stat-label{font-size:.74rem;text-transform:uppercase;letter-spacing:.07em;font-weight:650;opacity:.72;}
.stat-value{font-size:1.7rem;font-weight:800;line-height:1.25;}
.stat-sub{font-size:.82rem;opacity:.7;}
.focus{background:rgba(128,128,128,.06);border:1px solid rgba(128,128,128,.2);border-left:5px solid var(--tone);border-radius:14px;padding:1rem 1.1rem;margin-bottom:.7rem;}
.focus-market{font-weight:750;font-size:1.05rem;}
.focus-price{font-size:2.1rem;font-weight:800;line-height:1.2;margin-top:.2rem;}
.focus-price span{font-size:.95rem;font-weight:600;opacity:.6;}
.focus-change{font-weight:700;font-size:.95rem;margin-bottom:.6rem;}
.focus-row{display:flex;justify-content:space-between;font-size:.88rem;padding:.35rem 0;border-top:1px dashed rgba(128,128,128,.25);}
.focus-row span{opacity:.72;}
.badge{font-size:.72rem;font-weight:700;padding:.12rem .55rem;border-radius:999px;color:#fff;}
.mini{display:flex;justify-content:space-between;align-items:center;background:rgba(128,128,128,.06);border:1px solid rgba(128,128,128,.2);border-radius:12px;padding:.6rem .85rem;margin-bottom:.5rem;font-size:.88rem;}
.mini b{font-size:1rem;}
div[data-testid="stDataFrame"]{border:1px solid rgba(128,128,128,.18);border-radius:12px;overflow:hidden;}
div.stDownloadButton > button{border-radius:10px;font-weight:650;}
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# SMALL UI HELPERS
# All HTML is built on one line so Markdown never shows it as code.
# ============================================================

def hero(kicker, title, copy, chips):
    chips_html = "".join(
        f'<span class="chip"><span class="dot" style="background:{color}"></span>{text}</span>'
        for text, color in chips
    )
    st.markdown(
        f'<div class="hero"><div class="hero-kicker">{kicker}</div>'
        f'<div class="hero-title">{title}</div><div class="hero-copy">{copy}</div>'
        f'<div class="chip-row">{chips_html}</div></div>',
        unsafe_allow_html=True,
    )


def section(title, note=None, tone="#4F8FE8"):
    note_html = f'<p class="sec-note">{note}</p>' if note else ""
    st.markdown(
        f'<div class="sec"><span class="sec-bar" style="background:{tone}"></span>'
        f'<h3 class="sec-title">{title}</h3></div>{note_html}',
        unsafe_allow_html=True,
    )


def stat(label, value, sub="", tone="#4F8FE8", value_color=None):
    color = f"color:{value_color};" if value_color else ""
    st.markdown(
        f'<div class="stat" style="--tone:{tone}"><div class="stat-label">{label}</div>'
        f'<div class="stat-value" style="{color}">{value}</div>'
        f'<div class="stat-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def arrow(change):
    return "▲" if change > 0 else "▼" if change < 0 else "●"


def direction_color(change):
    return UP if change > 0 else DOWN if change < 0 else FLAT


def map_style():
    """Always use a light Carto basemap, regardless of the app theme."""
    return "open-street-map"

def normalize_model(value):
    return str(value).lower().replace("_", "").replace("-", "").replace(" ", "")


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():
    for file in [FORECAST_FILE, COMPARISON_FILE, CLEAN_DATA_FILE]:
        if not file.exists():
            raise FileNotFoundError(f"Missing project file: {file}")
    return (
        pd.read_csv(FORECAST_FILE),
        pd.read_csv(COMPARISON_FILE),
        pd.read_csv(CLEAN_DATA_FILE),
    )


try:
    forecasts, comparison, historical = load_data()
except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.stop()


# ============================================================
# MODEL SELECTION (shared sidebar switcher sets st.session_state["model"])
# ============================================================

if "model" not in st.session_state:
    selected_model = st.sidebar.selectbox(
        "Select Forecast Model", list(MODEL_COLUMNS.keys()), index=0, key="model"
    )
else:
    wanted = normalize_model(st.session_state["model"])
    selected_model = next(
        (m for m in MODEL_COLUMNS if normalize_model(m) == wanted), "Hybrid"
    )

forecast_column = MODEL_COLUMNS[selected_model]
is_naive = selected_model == "Naive"


# ============================================================
# PREPARE DATA
# ============================================================

historical["latitude"] = pd.to_numeric(historical["latitude"], errors="coerce")
historical["longitude"] = pd.to_numeric(historical["longitude"], errors="coerce")
coordinates = (
    historical.dropna(subset=["latitude", "longitude"])
    .groupby("market", as_index=False)
    .agg(latitude=("latitude", "first"), longitude=("longitude", "first"))
)

forecasts["last_price"] = pd.to_numeric(forecasts["last_price"], errors="coerce")
forecasts[forecast_column] = pd.to_numeric(forecasts[forecast_column], errors="coerce")

market_data = forecasts[["market", "last_price", forecast_column]].rename(
    columns={forecast_column: "forecast_price"}
)
market_data["price_change"] = market_data["forecast_price"] - market_data["last_price"]
market_data["change_percent"] = market_data["price_change"] / market_data["last_price"] * 100
market_data["price_direction"] = market_data["price_change"].apply(
    lambda v: "Price increase" if v > 0 else "Price decrease" if v < 0 else "No change"
)

comparison["Model"] = comparison["Model"].astype(str)
comparison["Market"] = comparison["Market"].astype(str)
selected_comparison = (
    comparison[comparison["Model"].apply(normalize_model) == normalize_model(selected_model)]
    [["Market", "beats_naive"]]
    .rename(columns={"Market": "market"})
)
selected_comparison["beats_naive"] = (
    selected_comparison["beats_naive"].astype(str).str.strip().str.lower()
    .map({"true": True, "false": False})
)

market_data = (
    market_data.merge(selected_comparison, on="market", how="left")
    .merge(coordinates, on="market", how="left")
    .dropna(subset=["last_price", "forecast_price"])
    .sort_values("market")
    .reset_index(drop=True)
)

if market_data.empty:
    st.error("No valid market forecast records were found.")
    st.stop()

increases = int((market_data["price_change"] > 0).sum())
decreases = int((market_data["price_change"] < 0).sum())
no_change = int((market_data["price_change"] == 0).sum())
beats_count = int(market_data["beats_naive"].eq(True).sum())
market_count = len(market_data)
avg_change = market_data["change_percent"].mean()


# ============================================================
# HEADER
# ============================================================

hero(
    "Market comparison",
    "How will prices move across the 10 markets?",
    f"Each dot is one market, coloured by the forecast change from {helpers.latest_month():%B} to {helpers.forecast_month():%B}. "
    "Pick a market on the right to see its numbers next to the Naive baseline.",
    [
        (f"Latest data: {helpers.latest_month():%b %Y}", "#4F8FE8"),
        (f"Forecasting: {helpers.forecast_month():%b %Y}", "#E47769"),
        (f"Model: {selected_model}", "#9870D5"),
        ("PHP per kg", "#20A89A"),
    ],
)


# ============================================================
# KPI ROW
# ============================================================

k1, k2, k3, k4 = st.columns(4, gap="medium")
with k1:
    stat("Markets", market_count, f"Average change {avg_change:+.1f}%", tone="#4F8FE8")
with k2:
    stat("Expected to rise", f"▲ {increases}", "markets", tone=UP, value_color=UP)
with k3:
    stat("Expected to fall", f"▼ {decreases}", "markets" + (f" · {no_change} flat" if no_change else ""),
         tone=DOWN, value_color=DOWN)
with k4:
    if is_naive:
        stat("Beats Naive", "—", "Naive is the baseline", tone="#929292")
    else:
        beat_color = "#20A89A" if beats_count >= market_count / 2 else "#E47769"
        stat("Beats Naive", f"{beats_count}/{market_count}", "markets in the test year",
             tone=beat_color, value_color=beat_color)


# ============================================================
# MAP + FOCUS PANEL
# ============================================================

section(
    "Forecast map",
    "Dot size shows how big the change is. Hover a dot for details.",
    tone="#20A89A",
)

map_col, side_col = st.columns([2.2, 1], gap="large")

with map_col:
    map_data = market_data.dropna(subset=["latitude", "longitude"]).copy()
    if map_data.empty:
        st.warning("Market coordinates are unavailable. Please check tomato_clean.csv.")
    else:
        map_data["label"] = [
            f"{arrow(c)} {p:+.1f}%" for c, p in zip(map_data["price_change"], map_data["change_percent"])
        ]
        map_data["dot_size"] = map_data["change_percent"].abs() + 4

        fig = px.scatter_map(
            map_data,
            lat="latitude",
            lon="longitude",
            color="price_direction",
            color_discrete_map=DIRECTION_COLORS,
            size="dot_size",
            size_max=26,
            text="label",
            hover_name="market",
            hover_data={
                "last_price": ":.2f",
                "forecast_price": ":.2f",
                "change_percent": ":+.2f",
                "latitude": False,
                "longitude": False,
                "dot_size": False,
                "label": False,
                "price_direction": False,
            },
            labels={
                "last_price": "Last price (PHP/kg)",
                "forecast_price": "Forecast (PHP/kg)",
                "change_percent": "Change (%)",
                "price_direction": "Direction",
            },
            center=dict(lat=12.3, lon=122.2),
            zoom=4.6,
            height=540,
            map_style=map_style(),
        )
        fig.update_traces(mode="markers+text", textposition="top center",
                          textfont=dict(size=12))
        for trace in fig.data:
            trace.textfont.color = trace.marker.color
        fig.update_layout(
            margin=dict(l=0, r=0, t=0, b=0),
            legend=dict(
                title_text="", orientation="h", yanchor="bottom", y=0.01,
                xanchor="left", x=0.01, bgcolor="rgba(128,128,128,0.15)",
            ),
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

with side_col:
    markets = market_data["market"].tolist()
    shared_market = st.session_state.get("market")
    default_index = markets.index(shared_market) if shared_market in markets else 0
    focus_market = st.selectbox("Focus on a market", markets, index=default_index,
                                key="mc_focus_market")

    row = market_data[market_data["market"] == focus_market].iloc[0]
    tone = direction_color(row["price_change"])

    if is_naive:
        badge = '<span class="badge" style="background:#929292">Baseline</span>'
    elif pd.notna(row["beats_naive"]) and bool(row["beats_naive"]):
        badge = '<span class="badge" style="background:#20A89A">Yes</span>'
    elif pd.notna(row["beats_naive"]):
        badge = '<span class="badge" style="background:#E47769">No</span>'
    else:
        badge = '<span class="badge" style="background:#929292">N/A</span>'

    st.markdown(
        f'<div class="focus" style="--tone:{tone}">'
        f'<div class="focus-market">📍 {focus_market}</div>'
        f'<div class="focus-price">₱{row["forecast_price"]:.2f}<span> /kg in {helpers.forecast_month():%b}</span></div>'
        f'<div class="focus-change" style="color:{tone}">{arrow(row["price_change"])} '
        f'₱{row["price_change"]:+.2f} ({row["change_percent"]:+.1f}%) vs {helpers.latest_month():%B}</div>'
        f'<div class="focus-row"><span>Last price ({helpers.latest_month():%b})</span><b>₱{row["last_price"]:.2f}</b></div>'
        f'<div class="focus-row"><span>Naive forecast</span><b>₱{row["last_price"]:.2f}</b></div>'
        f'<div class="focus-row"><span>Beats Naive (test year)</span>{badge}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    top_rise = market_data.loc[market_data["change_percent"].idxmax()]
    top_fall = market_data.loc[market_data["change_percent"].idxmin()]
    st.markdown(
        f'<div class="mini"><span>Largest rise<br><b>{top_rise["market"]}</b></span>'
        f'<b style="color:{direction_color(top_rise["price_change"])}">'
        f'{arrow(top_rise["price_change"])} {top_rise["change_percent"]:+.1f}%</b></div>'
        f'<div class="mini"><span>Largest drop<br><b>{top_fall["market"]}</b></span>'
        f'<b style="color:{direction_color(top_fall["price_change"])}">'
        f'{arrow(top_fall["price_change"])} {top_fall["change_percent"]:+.1f}%</b></div>',
        unsafe_allow_html=True,
    )

    if not is_naive and beats_count < market_count / 2:
        st.warning(f"{selected_model} does not beat Naive in most markets.")


# ============================================================
# TABLE
# ============================================================

section(
    "All markets",
    "Sorted by forecast change. Click any column header to re-sort.",
    tone="#9870D5",
)

table_data = market_data.sort_values("change_percent", ascending=False).copy()
table_data["direction"] = [
    f"{arrow(c)} {'Up' if c > 0 else 'Down' if c < 0 else 'Flat'}" for c in table_data["price_change"]
]
table_data = table_data[
    ["market", "direction", "last_price", "forecast_price", "price_change",
     "change_percent", "beats_naive"]
]

st.dataframe(
    table_data,
    width="stretch",
    hide_index=True,
    column_config={
        "market": st.column_config.TextColumn("Market"),
        "direction": st.column_config.TextColumn("Direction"),
        "last_price": st.column_config.NumberColumn(f"Last price ({helpers.latest_month():%b})", format="₱%.2f"),
        "forecast_price": st.column_config.NumberColumn(f"Forecast ({helpers.forecast_month():%b})", format="₱%.2f"),
        "price_change": st.column_config.NumberColumn("Change (PHP/kg)", format="%+.2f"),
        "change_percent": st.column_config.NumberColumn("Change (%)", format="%+.1f%%"),
        "beats_naive": st.column_config.CheckboxColumn(
            "Beats Naive", help="Lower test-year MAE than Naive in this market"
        ),
    },
)

if is_naive:
    st.caption("Naive is the baseline itself, so the Beats Naive column is empty.")

download_col, note_col = st.columns([1, 2.4], vertical_alignment="center")
with download_col:
    csv_data = table_data.assign(
        beats_naive=table_data["beats_naive"].map({True: "Yes", False: "No"}).fillna("N/A")
    ).rename(columns={
        "market": "Market", "direction": "Direction",
        "last_price": f"Last price {helpers.latest_month():%b} (PHP/kg)", "forecast_price": f"Forecast {helpers.forecast_month():%b} (PHP/kg)",
        "price_change": "Change (PHP/kg)", "change_percent": "Change (%)",
        "beats_naive": "Beats Naive",
    }).to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇ Download table (CSV)",
        data=csv_data,
        file_name=f"market_comparison_jul_2026_{forecast_column}.csv",
        mime="text/csv",
        width="stretch",
    )
with note_col:
    st.caption(
        "Forecasts are precomputed and are not retrained on this page. "
        "Beats Naive comes from final_per_market_comparison.csv."
    )