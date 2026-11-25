import streamlit as st


# ============================================================
# PAGE STYLING
# ============================================================

st.markdown(
    """
    <style>
        .block-container {
            width: 100%;
            max-width: none;
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            padding-left: clamp(1.5rem, 4.3vw, 4.5rem);
            padding-right: clamp(1.5rem, 4.3vw, 4.5rem);
        }

        @media (max-width: 700px) {
            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
            }
        }

        /* ---------- Global typography ---------- */
        .stMarkdown, .stText, .stCaption, div[data-testid="stMarkdownContainer"] {
            font-size: 1.02rem;
            line-height: 1.65;
        }
        div[data-testid="stCaptionContainer"] p {
            font-size: 0.92rem;
            line-height: 1.5;
        }

        /* ---------- Hero ---------- */
        .hero {
            position: relative;
            overflow: hidden;
            border-radius: 18px;
            padding: 1.8rem 2rem 1.6rem 2rem;
            margin-bottom: 0.4rem;
            background:
                radial-gradient(circle at 92% 10%, rgba(228,119,105,0.28), transparent 42%),
                radial-gradient(circle at 8% 100%, rgba(32,168,154,0.22), transparent 45%),
                linear-gradient(135deg, rgba(79,143,232,0.14), rgba(152,112,213,0.10));
            border: 1px solid rgba(128,128,128,0.22);
        }
        .hero-kicker {
            font-size: 1.2rem;
            font-weight: 800;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: #E47769;
            margin-bottom: 0.35rem;
        }
        .hero-title {
            font-size: 2.35rem;
            font-weight: 800;
            line-height: 1.15;
            margin: 0 0 0.5rem 0;
        }
        .hero-copy {
            font-size: 1.1rem;
            line-height: 1.65;
            opacity: 0.82;
            max-width: 760px;
            margin-bottom: 1rem;
        }
        .chip-row { display: flex; flex-wrap: wrap; gap: 0.5rem; }
        .chip {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.9rem;
            font-weight: 600;
            padding: 0.32rem 0.75rem;
            border-radius: 999px;
            background: rgba(128,128,128,0.12);
            border: 1px solid rgba(128,128,128,0.25);
        }
        .chip .dot {
            width: 8px; height: 8px; border-radius: 50%;
            background: var(--tone, #4F8FE8);
        }

        /* ---------- Section headings ---------- */
        .section-head {
            display: flex;
            align-items: baseline;
            gap: 0.7rem;
            margin: 1.6rem 0 0.2rem 0;
        }
        .section-num {
            font-size: 0.86rem;
            font-weight: 700;
            color: var(--tone, #4F8FE8);
            letter-spacing: 0.08em;
        }
        .section-title {
            font-size: 1.55rem;
            font-weight: 750;
            margin: 0;
        }
        .section-note {
            opacity: 0.68;
            font-size: 1rem;
            margin: 0 0 0.8rem 0;
        }

        /* ---------- Cards ---------- */
        .card {
            background: rgba(128,128,128,0.055);
            border: 1px solid rgba(128,128,128,0.20);
            border-top: 3px solid var(--tone, #4F8FE8);
            border-radius: 14px;
            padding: 1rem 1.1rem;
            height: 100%;
            min-height: 132px;
            margin-bottom: 0.9rem;
            transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
        }
        .card:hover {
            transform: translateY(-3px);
            box-shadow: 0 8px 22px rgba(0,0,0,0.12);
            border-color: var(--tone, #4F8FE8);
        }
        .card-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.45rem;
        }
        .card-icon {
            width: 34px; height: 34px;
            border-radius: 10px;
            display: flex; align-items: center; justify-content: center;
            font-size: 1.05rem;
            background: color-mix(in srgb, var(--tone, #4F8FE8) 18%, transparent);
        }
        .card-kicker {
            color: var(--tone, #4F8FE8);
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-weight: 700;
        }
        .card-title { font-weight: 700; font-size: 1.12rem; margin-bottom: 0.4rem; }
        .card-copy { font-size: 1rem; line-height: 1.6; opacity: 0.9; }
        .badge {
            font-size: 0.76rem;
            font-weight: 700;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            color: #fff;
            background: var(--tone, #4F8FE8);
        }

        .tone-blue   { --tone: #4F8FE8; }
        .tone-teal   { --tone: #20A89A; }
        .tone-purple { --tone: #9870D5; }
        .tone-coral  { --tone: #E47769; }
        .tone-green  { --tone: #65A86D; }
        .tone-gold   { --tone: #C99A3C; }

        /* ---------- Metrics ---------- */
        div[data-testid="stMetric"] {
            background: rgba(128,128,128,0.07);
            border: 1px solid rgba(128,128,128,0.20);
            border-radius: 14px;
            padding: 0.85rem 1rem;
        }
        div[data-testid="stMetricLabel"] p { font-size: 0.92rem; opacity: 0.85; }
        div[data-testid="stMetricValue"] { font-size: 1.6rem; font-weight: 700; }

        /* ---------- Methodology summary ---------- */
        .method-summary {
            font-size: 1rem;
            line-height: 1.7;
            opacity: 0.9;
            margin: 0 0 0.9rem 0;
        }

        /* ---------- Method steps ---------- */
        .step {
            display: flex;
            gap: 0.85rem;
            padding: 0.8rem 0;
            border-bottom: 1px dashed rgba(128,128,128,0.25);
        }
        .step:last-child { border-bottom: none; }
        .step-num {
            flex: 0 0 34px;
            height: 34px;
            border-radius: 50%;
            display: flex; align-items: center; justify-content: center;
            font-weight: 800; font-size: 0.95rem;
            color: #fff;
            background: var(--tone, #4F8FE8);
        }
        .step-title { font-weight: 700; font-size: 1.05rem; margin-bottom: 0.2rem; }
        .step-copy { font-size: 0.98rem; line-height: 1.6; opacity: 0.9; }

        /* ---------- Team ---------- */
        .avatar {
            width: 44px; height: 44px; border-radius: 50%;
            display: flex; align-items: center; justify-content: center;
            font-weight: 800; color: #fff;
            background: linear-gradient(135deg, var(--tone, #4F8FE8), rgba(0,0,0,0.25));
            margin-bottom: 0.55rem;
        }

        div.stLinkButton > a {
            border-radius: 10px;
            border-color: rgba(32,168,154,0.55);
        }
        div.stLinkButton > a:hover { border-color: #20A89A; color: #20A89A; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SMALL RENDER HELPERS (local to this page)
# ============================================================

def section(num, title, note=None, tone="blue"):
    note_html = f'<p class="section-note">{note}</p>' if note else ""
    html = (
        f'<div class="section-head tone-{tone}">'
        f'<span class="section-num">{num}</span>'
        f'<h3 class="section-title">{title}</h3>'
        f'</div>{note_html}'
    )
    st.markdown(html, unsafe_allow_html=True)


def card(title, copy, tone="blue", kicker="", icon="", badge=""):
    icon_html = f'<div class="card-icon">{icon}</div>' if icon else ""
    kicker_html = f'<div class="card-kicker">{kicker}</div>' if kicker else ""
    badge_html = f'<span class="badge">{badge}</span>' if badge else ""
    top = ""
    if icon_html or badge_html:
        top = f'<div class="card-top">{icon_html}{badge_html}</div>'
    # Built on one line: blank lines + indentation make Markdown show raw HTML as code.
    html = (
        f'<div class="card tone-{tone}">'
        f'{top}{kicker_html}'
        f'<div class="card-title">{title}</div>'
        f'<div class="card-copy">{copy}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def card_grid(items, n_cols=3):
    """items: list of dicts passed to card(). Fills rows left to right."""
    for start in range(0, len(items), n_cols):
        cols = st.columns(n_cols, gap="medium")
        for col, item in zip(cols, items[start:start + n_cols]):
            with col:
                card(**item)


# ============================================================
# HERO
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">About this project</div>
        <div class="hero-title">Tomato Price Forecast App</div>
        <div class="hero-copy">
            This application presents next-month retail tomato price forecasts for 10 Philippine markets.
            Each forecast is accompanied by a last-month baseline to support a direct
            comparison of model performance.
        </div>
        <div class="chip-row">
            <span class="chip tone-blue"><span class="dot"></span>Latest data: Jun 2026</span>
            <span class="chip tone-coral"><span class="dot"></span>Forecasting: Jul 2026</span>
            <span class="chip tone-teal"><span class="dot"></span>10 markets</span>
            <span class="chip tone-purple"><span class="dot"></span>PHP per kg</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 01 OVERVIEW
# ============================================================

section("01", "Project overview", tone="blue")

overview_col, stats_col = st.columns([1.6, 1], gap="large")

with overview_col:
    st.markdown(
        """
        The app presents precomputed machine-learning forecasts of retail
        tomato prices for 10 Philippine markets. You can check one market's
        forecast, compare markets on a map, review model accuracy, explore
        historical price patterns, and compare predictions with actual prices.

        It is built with Streamlit and reads the project's prepared datasets
        and saved models. Models are **not retrained** when a page opens.
        """
    )

with stats_col:
    s1, s2 = st.columns(2)
    s1.metric("Markets", "10")
    s2.metric("Horizon", "1 month")
    st.metric("Historical coverage", "May 2020 – Jun 2026")

st.caption(
    "Only markets with complete price series are included, so results do not "
    "represent every market in the source dataset."
)


# ============================================================
# 02 PAGES
# ============================================================

section("02", "Application pages", "Overview of the available pages and their functions.", tone="teal")

card_grid([
    dict(title="Forecast", tone="blue", kicker="Page 1",
         copy="Next-month forecast with a typical-error range, the previous month's "
              "price, the Naive baseline, and the percentage change."),
    dict(title="Market comparison", tone="teal", kicker="Page 2",
         copy="Geographic comparison of all 10 markets by forecast change, accompanied by a "
              "sortable data table."),
    dict(title="Model performance", tone="purple", kicker="Page 3",
         copy="Test-period accuracy for each model, with the Naive model presented first "
              "as the baseline for comparison."),
    dict(title="Forecast vs actual", tone="coral", kicker="Page 4",
         copy="Backtesting results from July 2025 to June 2026, including predicted and actual prices "
              "and percentage error."),
    dict(title="Add actual prices", tone="green", kicker="Page 5 · optional",
         copy="Enter actual prices for the next month to update the forecast horizon "
              "by one month."),
    dict(title="Explore the data", tone="gold", kicker="Page 6",
         copy="Historical trends, seasonal patterns, a year-month heatmap, and typhoon counts, "
              "with market and date filters for focused analysis."),
])


# ============================================================
# 03 MODELS
# ============================================================

section("03", "Forecasting models",
        "Select a forecasting model in the sidebar. The selected model is applied across the application.", tone="purple")

card_grid([
    dict(title="Hybrid", icon="⚖️", tone="purple", badge="Default",
         kicker="Blend",
         copy="An equal-weight combination of the Naive forecast and the best-performing individual model."),
    dict(title="RF standard", icon="🌲", tone="teal", kicker="Random Forest",
         copy="A Random Forest model trained to estimate the tomato price directly."),
    dict(title="RF residual", icon="🌳", tone="green", kicker="Random Forest",
         copy="A Random Forest model trained to estimate the change from the previous month's price."),
    dict(title="Linear Regression", icon="📐", tone="blue", kicker="Linear",
         copy="A linear model that uses the project's year and month features."),
    dict(title="Naive", icon="↩️", tone="gold", badge="Baseline", kicker="Reference",
         copy="The forecast for the next month is equal to the previous month's price. All models are "
              "evaluated against this baseline."),
], n_cols=3)


# ============================================================
# 04 METHOD
# ============================================================

section("04", "Methodology", tone="coral")

method_col, perf_col = st.columns([1.25, 1], gap="large")

with method_col:
    st.markdown(
        """
        The study uses monthly retail tomato prices obtained through the World Food Programme
        dataset for the Philippines, covering May 2020 to June 2026 across 10 markets with
        complete records. The cleaned price data are combined with historical typhoon activity
        information from NOAA IBTrACS for the project's relevant features. Forecasting models
        are configured using two validation folds, with settings kept fixed before evaluation
        on the held-out period from July 2025 to June 2026. Model performance is assessed
        primarily through Mean Absolute Error (MAE), with Mean Absolute Percentage Error
        (MAPE) as a secondary measure, and results are compared against the Naive
        last-month-price baseline.
        """
    )
    steps = [
        ("blue", "Prepare the data",
         "Monthly WFP retail prices for 10 complete markets (May 2020 – Jun 2026) "
         "are cleaned and combined with typhoon counts from NOAA IBTrACS."),
        ("teal", "Select model settings using validation data",
         "Random Forest settings were selected using two validation folds and were not based on "
         "the test year. The selected settings remain fixed as documented in training_metadata.csv."),
        ("purple", "Evaluate using a held-out test period",
         "Each model forecasts Jul 2025 – Jun 2026 one month at a time and is "
         "scored by MAE (PHP/kg) first and MAPE second."),
        ("coral", "Compare against the Naive baseline",
         "Each forecast is presented alongside the previous month's price. The application indicates "
         "when a model does not outperform the baseline."),
    ]
    html = "".join(
        f'<div class="step tone-{tone}">'
        f'<div class="step-num">{i}</div>'
        f'<div><div class="step-title">{title}</div>'
        f'<div class="step-copy">{copy}</div></div>'
        f'</div>'
        for i, (tone, title, copy) in enumerate(steps, start=1)
    )
    st.markdown(html, unsafe_allow_html=True)

with perf_col:
    st.markdown("**Test-year result (Jul 2025 – Jun 2026)**")
    p1, p2 = st.columns(2)
    p1.metric("Hybrid MAE", "₱11.99/kg", delta="-0.41 vs Naive",
              delta_color="inverse")
    p2.metric("Naive MAE", "₱12.40/kg")
    st.metric("Markets where Hybrid beats Naive", "7 of 10")
    st.caption(
        "The Hybrid model achieved an MAE of PHP 11.99/kg, compared with PHP 12.40/kg "
        "for the Naive baseline. This represents a modest improvement. A lower MAE "
        "indicates a smaller average prediction error."
    )


# ============================================================
# 05 DATA SOURCES
# ============================================================

section("05", "Data sources", tone="teal")

src1, src2 = st.columns(2, gap="medium")

with src1:
    card(title="World Food Programme (WFP)", icon="🍅", tone="teal",
         kicker="Retail price data",
         copy="Food Prices for Philippines, accessed through the "
              "Humanitarian Data Exchange (HDX).")
    st.link_button(
        "Open WFP dataset ↗",
        "https://data.humdata.org/dataset/wfp-food-prices-for-philippines",
        use_container_width=True,
    )

with src2:
    card(title="NOAA IBTrACS", icon="🌀", tone="purple",
         kicker="Typhoon data",
         copy="International Best Track Archive for Climate Stewardship.")
    st.link_button(
        "Open NOAA IBTrACS ↗",
        "https://www.ncei.noaa.gov/products/international-best-track-archive",
        use_container_width=True,
    )


# ============================================================
# 06 LIMITATIONS
# ============================================================

section("06", "Limitations",
        "The following constraints should be considered when interpreting the results.", tone="gold")

card_grid([
    dict(title="Market coverage", tone="blue",
         copy="The analysis includes 10 of the 63 markets with complete price series; therefore, "
              "the findings do not represent all markets in the Philippines."),
    dict(title="Short history", tone="teal",
         copy="The available historical price data covers May 2020 through June 2026."),
    dict(title="Small margin over Naive", tone="purple",
         copy="The Hybrid model's test MAE is only modestly lower than that of the Naive "
              "baseline."),
    dict(title="Storm file end date", tone="green",
         copy="IBTrACS records are available through 2026. Typhoon features are therefore "
              "disabled for later months. The presence of a storm does not, by itself, "
              "establish an effect on tomato prices."),
    dict(title="Demo forecast", tone="gold",
         copy="July 2026 is a completed period and is presented for demonstration purposes, "
              "rather than as a current forecast."),
    dict(title="Session-only entries", tone="coral",
         copy="Prices entered through Add Actual Prices are retained only for the current session. "
              "Use Reset to restore the original data."),
])

with st.expander("App rules and implementation notes"):
    st.markdown(
        """
        - The application does not modify the original raw data.
        - Forecasts are precomputed, and models are not retrained when a page is loaded.
        - Random Forest settings remain fixed according to `training_metadata.csv`.
        - Entered actual prices advance the forecast horizon by one month only.
        - Typhoon features are disabled for months beyond the coverage of the storm dataset.
        """
    )


# ============================================================
# 07 TEAM
# ============================================================

section("07", "Project team", tone="blue")

team = [
    ("Katrice Joy Garnado", "KG", "Member 1", "blue",
     "Application structure, shared helper functions, Forecast page, dependencies, and deployment."),
    ("Mary Julith Poniente", "MP", "Member 2", "teal",
     "Forecast-versus-actual page, actual price entry, accuracy utilities, and forecast log."),
    ("Cyrene Nathalie Fedoc", "CF", "Member 3", "purple",
     "Market comparison, Model performance, Explore the data, About page, and README screenshots."),
]

team_cols = st.columns(3, gap="medium")
for col, (name, initials, role, tone, resp) in zip(team_cols, team):
    with col:
        st.markdown(
            f'<div class="card tone-{tone}">'
            f'<div class="avatar">{initials}</div>'
            f'<div class="card-kicker">{role}</div>'
            f'<div class="card-title">{name}</div>'
            f'<div class="card-copy">{resp}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()
st.caption("Tomato Price Forecast Application · Data sources: WFP/HDX and NOAA IBTrACS · Prices are expressed in PHP per kilogram.")