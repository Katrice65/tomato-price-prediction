from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# FILES AND CONSTANTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PRICE_FILE = PROJECT_ROOT / "data" / "interim" / "tomato_clean.csv"
SEASONALITY_FILE = PROJECT_ROOT / "reports" / "tables" / "c_seasonality.csv"
TYPHOON_FILE = PROJECT_ROOT / "data" / "raw" / "ibtracs_philippines_unique_storms_2020_2026.csv"

UP, DOWN, STORM = "#E05A5A", "#2DA879", "#9870D5"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ============================================================
# STYLING
# ============================================================

st.markdown(
    """
<style>
.block-container{
    max-width:none !important;
    width:100%;
    padding-top:1.5rem;
    padding-bottom:2.5rem;
    padding-left:clamp(1.4rem, 4.3vw, 4.5rem);
    padding-right:clamp(1.4rem, 4.3vw, 4.5rem);
}
.hero{
    border-radius:18px;
    padding:1.7rem 2rem 1.5rem;
    margin-bottom:.8rem;
    border:1px solid rgba(128,128,128,.22);
    background:radial-gradient(circle at 92% 10%,rgba(228,119,105,.26),transparent 42%),
               radial-gradient(circle at 8% 100%,rgba(32,168,154,.20),transparent 45%),
               linear-gradient(135deg,rgba(79,143,232,.14),rgba(152,112,213,.10));
}
.hero-kicker{
    font-size:clamp(2rem, 3vw, 2.65rem);
    font-weight:850;
    letter-spacing:.035em;
    text-transform:uppercase;
    color:#E47769;
    line-height:1.08;
    margin-bottom:.55rem;
}
.hero-title{
    font-size:1.3rem;
    font-weight:700;
    line-height:1.3;
    margin-bottom:.5rem;
}
.hero-copy{font-size:1rem;line-height:1.6;opacity:.84;max-width:900px;margin-bottom:1rem;}
.chip-row{display:flex;flex-wrap:wrap;gap:.55rem;}
.chip{display:inline-flex;align-items:center;gap:.4rem;font-size:.86rem;font-weight:650;padding:.38rem .82rem;border-radius:999px;background:rgba(128,128,128,.12);border:1px solid rgba(128,128,128,.25);}
.chip .dot{width:8px;height:8px;border-radius:50%;}
.sec-note{opacity:.72;font-size:.95rem;margin:0 0 .7rem;}
.stat{background:rgba(128,128,128,.06);border:1px solid rgba(128,128,128,.2);border-top:3px solid var(--tone);border-radius:14px;padding:.95rem 1.1rem;margin-bottom:.45rem;}
.stat-label{font-size:.8rem;text-transform:uppercase;letter-spacing:.07em;font-weight:700;opacity:.76;}
.stat-value{font-size:1.7rem;font-weight:800;line-height:1.25;}
.stat-sub{font-size:.88rem;opacity:.74;}

/* Section buttons. Each button has a key, so Streamlit gives it the class st-key-<key>. */
div[class*="st-key-nav_"] button{
    width:100%;
    min-height:3rem;
    border-radius:999px !important;
    border:2px solid transparent !important;
    transition:filter .15s ease, transform .15s ease, opacity .15s ease;
}
div[class*="st-key-nav_"] button p{color:#FFFFFF !important;font-weight:800 !important;font-size:1rem !important;}
div[class*="st-key-nav_"] button:hover{filter:brightness(1.12);transform:translateY(-1px);}
.st-key-nav_trend button{background:#4F8FE8 !important;}
.st-key-nav_season button{background:#20A89A !important;}
.st-key-nav_heat button{background:#C99A3C !important;}
.st-key-nav_change button{background:#E47769 !important;}
.st-key-nav_storm button{background:#9870D5 !important;}
/* Not-selected buttons are faded; the selected one gets a ring. */
div[class*="st-key-nav_"] button[kind="secondary"],
div[class*="st-key-nav_"] button[data-testid*="secondary"]{opacity:.5;}
div[class*="st-key-nav_"] button[kind="primary"],
div[class*="st-key-nav_"] button[data-testid*="primary"]{opacity:1;box-shadow:0 0 0 3px rgba(255,255,255,.25),0 5px 14px rgba(0,0,0,.25) !important;}
.nav-line{border-top:1px solid rgba(128,128,128,.22);margin:1.6rem 0 .9rem;}
@media (max-width:700px){
    .hero{padding:1.3rem;}
    .hero-kicker{font-size:1.8rem;}
    .hero-title{font-size:1.12rem;}
}
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# SMALL UI HELPERS (one-line HTML so Markdown never shows it as code)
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


def note(text):
    st.markdown(f'<p class="sec-note">{text}</p>', unsafe_allow_html=True)


def stat(label, value, sub="", tone="#4F8FE8", value_color=None):
    color = f"color:{value_color};" if value_color else ""
    st.markdown(
        f'<div class="stat" style="--tone:{tone}"><div class="stat-label">{label}</div>'
        f'<div class="stat-value" style="{color}">{value}</div>'
        f'<div class="stat-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def show(fig):
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():
    for file in [PRICE_FILE, SEASONALITY_FILE, TYPHOON_FILE]:
        if not file.exists():
            raise FileNotFoundError(f"Missing project file: {file}")

    prices = pd.read_csv(PRICE_FILE)
    seasonality = pd.read_csv(SEASONALITY_FILE)
    typhoons = pd.read_csv(TYPHOON_FILE)
    for df in (prices, seasonality, typhoons):
        df.columns = df.columns.str.strip()

    prices["date"] = pd.to_datetime(prices["date"], errors="coerce")
    prices["price"] = pd.to_numeric(prices["price"], errors="coerce")
    prices = prices.dropna(subset=["date", "market", "price"])
    prices["month_date"] = prices["date"].dt.to_period("M").dt.to_timestamp()

    seasonality["month"] = pd.to_numeric(seasonality["month"], errors="coerce")
    seasonality["seasonal_deviation"] = pd.to_numeric(seasonality["seasonal_deviation"], errors="coerce")
    seasonality = seasonality.dropna(subset=["month", "seasonal_deviation"]).sort_values("month")

    typhoons["STORM_START_DATE"] = pd.to_datetime(typhoons["STORM_START_DATE"], errors="coerce")
    typhoons["MAX_WIND_KTS"] = pd.to_numeric(typhoons["MAX_WIND_KTS"], errors="coerce")
    typhoons = typhoons.dropna(subset=["SID", "STORM_START_DATE"]).drop_duplicates(subset=["SID"])

    return prices, seasonality, typhoons


try:
    prices, seasonality, typhoons = load_data()
except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.stop()


# ============================================================
# HEADER
# ============================================================

first_month = prices["month_date"].min()
last_month = prices["month_date"].max()

hero(
    "EXPLORE THE DATA",
    "What has happened to tomato prices so far?",
    "Look at the history behind the forecasts: long-term trends, which months are "
    "usually expensive, and how often typhoons hit.",
    [
        (f"{first_month:%b %Y} – {last_month:%b %Y}", "#4F8FE8"),
        (f"{prices['market'].nunique()} markets", "#20A89A"),
        ("PHP per kg", "#E47769"),
    ],
)


# ============================================================
# FILTER BAR (on the page, so the shared sidebar stays clean)
# ============================================================

with st.container(border=True):
    f1, f2 = st.columns([1, 2.2], gap="large")
    with f1:
        markets = sorted(prices["market"].unique())
        selected_market = st.selectbox(
            "🏪 Market", ["All markets"] + markets, key="explore_market"
        )
    with f2:
        month_options = list(pd.DatetimeIndex(prices["month_date"].unique()).sort_values())
        start_month, end_month = st.select_slider(
            "🗓️ Period",
            options=month_options,
            value=(month_options[0], month_options[-1]),
            format_func=lambda d: d.strftime("%b %Y"),
            key="explore_period",
        )

start_date = start_month.date()
end_date = (end_month + pd.offsets.MonthEnd(0)).date()

filtered = prices[(prices["month_date"] >= start_month) & (prices["month_date"] <= end_month)]
if selected_market != "All markets":
    filtered = filtered[filtered["market"] == selected_market]

if filtered.empty:
    st.warning("No price records found for the selected filters.")
    st.stop()

monthly = filtered.groupby(["month_date", "market"], as_index=False)["price"].mean()
overall = monthly.groupby("month_date", as_index=False)["price"].mean()


# ============================================================
# KPI ROW
# ============================================================

start_avg, end_avg = overall["price"].iloc[0], overall["price"].iloc[-1]
period_change = (end_avg - start_avg) / start_avg * 100 if start_avg else 0.0
peak = overall.loc[overall["price"].idxmax()]
low = overall.loc[overall["price"].idxmin()]

k1, k2, k3, k4 = st.columns(4, gap="medium")
with k1:
    stat("Average price", f"₱{filtered['price'].mean():.2f}",
         f"{len(filtered):,} records · {filtered['market'].nunique()} markets", tone="#4F8FE8")
with k2:
    chg_color = UP if period_change > 0 else DOWN
    stat("Change over period", f"{period_change:+.1f}%",
         f"₱{start_avg:.2f} → ₱{end_avg:.2f}", tone=chg_color, value_color=chg_color)
with k3:
    stat("Highest month", f"₱{peak['price']:.2f}", f"{peak['month_date']:%b %Y}", tone=UP)
with k4:
    stat("Lowest month", f"₱{low['price']:.2f}", f"{low['month_date']:%b %Y}", tone=DOWN)


# ============================================================
# TABS
# ============================================================

SECTIONS = [
    ("trend", "Trend"),
    ("season", "Seasonality"),
    ("heat", "Year × month"),
    ("change", "Monthly changes"),
    ("storm", "Typhoons"),
]

if "explore_view" not in st.session_state:
    st.session_state["explore_view"] = "trend"


def set_view(view):
    st.session_state["explore_view"] = view


st.markdown('<div class="nav-line"></div>', unsafe_allow_html=True)
nav_cols = st.columns(len(SECTIONS), gap="small")
for col, (key, label) in zip(nav_cols, SECTIONS):
    with col:
        st.button(
            label,
            key=f"nav_{key}",
            type="primary" if st.session_state["explore_view"] == key else "secondary",
            on_click=set_view,
            args=(key,),
            use_container_width=True,
        )

view = st.session_state["explore_view"]

# ---------- Trend ----------
if view == "trend":
    note("Monthly average price per market. Pick a few markets to keep the chart readable.")
    available = sorted(monthly["market"].unique())
    default = [selected_market] if selected_market != "All markets" else available[:3]

    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    with c1:
        chosen = st.multiselect("Markets shown", available, default=default,
                                key="explore_trend_markets")
    with c2:
        show_avg = st.toggle("Show average line", value=True, key="explore_trend_avg")

    if not chosen:
        st.info("Select at least one market to display the trend chart.")
    else:
        data = monthly[monthly["market"].isin(chosen)]
        fig = px.line(data, x="month_date", y="price", color="market",
                      labels={"month_date": "", "price": "PHP/kg", "market": "Market"})
        if show_avg:
            fig.add_trace(go.Scatter(
                x=overall["month_date"], y=overall["price"], name="Average (filter)",
                line=dict(color="#929292", width=3, dash="dot"),
            ))
        fig.update_layout(height=430, hovermode="x unified", legend_title="",
                          margin=dict(l=10, r=10, t=10, b=10),
                          legend=dict(orientation="h", y=-0.15))
        fig.update_yaxes(tickprefix="₱")
        show(fig)

# ---------- Seasonality ----------
if view == "season":
    note("How far each month usually sits above or below the yearly average. "
         "Red months are usually expensive, green months cheap.")
    colors = [UP if v > 0 else DOWN for v in seasonality["seasonal_deviation"]]
    fig = go.Figure(go.Bar(
        x=seasonality["month_name"], y=seasonality["seasonal_deviation"],
        marker_color=colors,
        text=[f"{v:+.1f}" for v in seasonality["seasonal_deviation"]],
        textposition="outside", cliponaxis=False,
        hovertemplate="%{x}: %{y:+.2f} PHP/kg vs average<extra></extra>",
    ))
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    fig.update_layout(height=420, yaxis_title="Deviation (PHP/kg)", xaxis_title="",
                      margin=dict(l=10, r=10, t=20, b=10))
    show(fig)
    st.caption("Precomputed from all markets and the full period; the filters above do not change this chart.")

# ---------- Heatmap ----------
if view == "heat":
    note("Average price for every year and month. Darker cells are more expensive.")
    heat = filtered.assign(year=filtered["date"].dt.year, month=filtered["date"].dt.month)
    pivot = heat.pivot_table(index="year", columns="month", values="price", aggfunc="mean")
    pivot = pivot.reindex(columns=range(1, 13))
    fig = go.Figure(go.Heatmap(
        z=pivot.values, x=MONTHS, y=pivot.index.astype(str),
        colorscale="YlOrRd", colorbar=dict(title="₱/kg"),
        texttemplate="%{z:.0f}", textfont=dict(size=11),
        hovertemplate="%{x} %{y}<br>Average ₱%{z:.2f}/kg<extra></extra>",
        xgap=2, ygap=2,
    ))
    fig.update_layout(height=max(300, 70 * len(pivot) + 60), yaxis=dict(autorange="reversed"),
                      xaxis_title="", yaxis_title="", margin=dict(l=10, r=10, t=10, b=10))
    show(fig)

# ---------- Monthly changes ----------
if view == "change":
    note("Change from one month to the next. Red bars are price increases, green bars decreases.")
    changes = monthly.sort_values(["market", "month_date"]).copy()
    changes["price_change"] = changes.groupby("market")["price"].diff()
    changes = changes.dropna(subset=["price_change"])

    if changes.empty:
        st.info("There are not enough monthly records to calculate price changes.")
    else:
        change_markets = sorted(changes["market"].unique())
        default_market = selected_market if selected_market in change_markets else change_markets[0]
        change_market = st.selectbox("Market", change_markets,
                                     index=change_markets.index(default_market),
                                     key="explore_change_market")
        data = changes[changes["market"] == change_market]

        rise = data.loc[data["price_change"].idxmax()]
        drop = data.loc[data["price_change"].idxmin()]
        s1, s2 = st.columns(2, gap="medium")
        with s1:
            stat("Biggest jump", f"▲ ₱{rise['price_change']:.2f}", f"{rise['month_date']:%b %Y}",
                 tone=UP, value_color=UP)
        with s2:
            stat("Biggest drop", f"▼ ₱{abs(drop['price_change']):.2f}", f"{drop['month_date']:%b %Y}",
                 tone=DOWN, value_color=DOWN)

        fig = go.Figure(go.Bar(
            x=data["month_date"], y=data["price_change"],
            marker_color=[UP if v > 0 else DOWN for v in data["price_change"]],
            hovertemplate="%{x|%b %Y}: %{y:+.2f} PHP/kg<extra></extra>",
        ))
        fig.add_hline(y=0, line_color="gray")
        fig.update_layout(height=360, yaxis_title="Change (PHP/kg)", xaxis_title="",
                          margin=dict(l=10, r=10, t=10, b=10))
        show(fig)

# ---------- Typhoons ----------
if view == "storm":
    note("Unique storms that started in the selected period. The market filter does not "
         "apply here, because storms are not linked to single markets.")
    storms = typhoons[
        (typhoons["STORM_START_DATE"].dt.date >= start_date)
        & (typhoons["STORM_START_DATE"].dt.date <= end_date)
    ].copy()

    if storms.empty:
        st.info("No recorded storm starts in the selected period.")
    else:
        storms["month_date"] = storms["STORM_START_DATE"].dt.to_period("M").dt.to_timestamp()
        per_month = storms.groupby("month_date")["SID"].nunique().reset_index(name="storms")
        busiest = per_month.loc[per_month["storms"].idxmax()]
        winds = storms["MAX_WIND_KTS"].dropna()

        s1, s2, s3 = st.columns(3, gap="medium")
        with s1:
            stat("Unique storms", f"{storms['SID'].nunique():,}", "in the selected period", tone=STORM)
        with s2:
            stat("Strongest wind", f"{winds.max():.0f} kt" if not winds.empty else "—",
                 "maximum sustained", tone=STORM)
        with s3:
            stat("Busiest month", f"{int(busiest['storms'])} storms",
                 f"{busiest['month_date']:%b %Y}", tone=STORM)

        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("**Storm starts by month**")
            fig = px.bar(per_month, x="month_date", y="storms", text="storms",
                         labels={"month_date": "", "storms": "Storms"})
            fig.update_traces(marker_color=STORM)
            fig.update_layout(height=340, margin=dict(l=5, r=5, t=10, b=5))
            show(fig)
        with c2:
            st.markdown("**Affected island groups**")
            if "AFFECTED_ISLAND_GROUPS" in storms.columns:
                islands = (
                    storms["AFFECTED_ISLAND_GROUPS"].dropna().str.split(",").explode().str.strip()
                )
                islands = islands[islands != ""].value_counts().reset_index()
                islands.columns = ["Island group", "Storms"]
            else:
                islands = pd.DataFrame()
            if islands.empty:
                st.caption("Affected island-group information is unavailable.")
            else:
                fig = px.bar(islands, x="Storms", y="Island group", orientation="h", text="Storms")
                fig.update_traces(marker_color="#4F8FE8")
                fig.update_layout(height=340, yaxis_title="", yaxis=dict(autorange="reversed"),
                                  margin=dict(l=5, r=5, t=10, b=5))
                show(fig)

        st.caption("Each storm is counted once by its SID and start date, not by storm days.")

    st.warning("Storm records are context only. A storm in the data does not prove it changed tomato prices.")


# ============================================================
# SOURCES
# ============================================================

with st.expander("Data sources and filters"):
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            "**Tomato prices** – `data/interim/tomato_clean.csv` (WFP via HDX): monthly prices, "
            "markets and coordinates.\n\n"
            "**Seasonality** – `reports/tables/c_seasonality.csv`: monthly deviation from the average."
        )
    with c2:
        st.markdown(
            "**Typhoons** – `data/raw/ibtracs_philippines_unique_storms_2020_2026.csv` (NOAA IBTrACS).\n\n"
            "**Filters** – market and period apply to price charts; only the period applies to typhoons."
        )