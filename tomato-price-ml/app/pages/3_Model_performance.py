from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# FILES AND CONSTANTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TABLE_FILE = PROJECT_ROOT / "reports" / "tables" / "final_model_comparison.csv"
PER_MARKET_FILE = PROJECT_ROOT / "reports" / "tables" / "final_per_market_comparison.csv"
ASSETS_DIR = PROJECT_ROOT / "app" / "assets"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

GOOD, BAD, BASE = "#20A89A", "#E47769", "#929292"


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
    padding-bottom:2rem;
    padding-left:clamp(1.5rem,4.3vw,4.5rem);
    padding-right:clamp(1.5rem,4.3vw,4.5rem);
}
.hero{border-radius:18px;padding:1.6rem 1.9rem 1.4rem;margin-bottom:.6rem;border:1px solid rgba(128,128,128,.22);background:radial-gradient(circle at 92% 10%,rgba(228,119,105,.26),transparent 42%),radial-gradient(circle at 8% 100%,rgba(32,168,154,.20),transparent 45%),linear-gradient(135deg,rgba(79,143,232,.14),rgba(152,112,213,.10));}
.hero-kicker{font-size:2.15rem;font-weight:850;letter-spacing:.035em;text-transform:uppercase;color:#E47769;line-height:1.12;margin-bottom:.55rem;}
.hero-title{display:block;font-size:1.3rem;font-weight:700;line-height:1.35;margin:0 0 .45rem 0;}
.hero-copy{font-size:1rem;line-height:1.55;opacity:.84;max-width:none;margin-bottom:.9rem;}
@media (max-width: 640px){.hero-kicker{font-size:1.65rem;}.hero-title{font-size:1.1rem;}}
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
.callout{border-radius:14px;padding:1rem 1.2rem;margin:.3rem 0 .6rem;border:1px solid rgba(128,128,128,.2);border-left:5px solid var(--tone);background:rgba(128,128,128,.06);}
.callout-title{font-size:1.15rem;font-weight:750;margin-bottom:.25rem;}
.callout-copy{font-size:.92rem;line-height:1.55;opacity:.85;}
.mcard{background:rgba(128,128,128,.06);border:1px solid rgba(128,128,128,.2);border-top:3px solid var(--tone);border-radius:14px;padding:.9rem 1rem;margin-bottom:.8rem;}
.mcard-top{display:flex;justify-content:space-between;align-items:center;margin-bottom:.2rem;}
.mcard-rank{font-size:.72rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;opacity:.65;}
.mcard-title{font-weight:750;font-size:1.02rem;}
.mcard-mae{font-size:1.5rem;font-weight:800;margin:.15rem 0;}
.mcard-mae span{font-size:.85rem;font-weight:600;opacity:.6;}
.mcard-diff{font-size:.86rem;font-weight:650;}
.badge{font-size:.7rem;font-weight:700;padding:.12rem .55rem;border-radius:999px;color:#fff;}
div[data-testid="stDataFrame"]{border:1px solid rgba(128,128,128,.18);border-radius:12px;overflow:hidden;}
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


def find_figure(name):
    """Prefer the copy in app/assets/, fall back to reports/figures/."""
    for folder in (ASSETS_DIR, FIGURES_DIR):
        path = folder / name
        if path.exists():
            return path
    return None


def normalize_model(value):
    return str(value).lower().replace("_", "").replace("-", "").replace(" ", "")


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_performance():
    if not TABLE_FILE.exists():
        raise FileNotFoundError(f"Missing file: {TABLE_FILE}")
    return pd.read_csv(TABLE_FILE)


@st.cache_data
def load_per_market():
    return pd.read_csv(PER_MARKET_FILE) if PER_MARKET_FILE.exists() else None


try:
    performance = load_performance()
except Exception as error:
    st.error(f"Unable to load model performance data: {error}")
    st.stop()

per_market = load_per_market()


# ============================================================
# PREPARE DATA
# ============================================================

performance.columns = performance.columns.str.strip()
performance["Model"] = performance["Model"].astype(str)

mape_column = next((c for c in performance.columns if c.upper().startswith("MAPE")), None)
numeric_columns = ["MAE", "RMSE", "R2"] + ([mape_column] if mape_column else [])
for column in numeric_columns:
    if column in performance.columns:
        performance[column] = pd.to_numeric(performance[column], errors="coerce")

performance = performance.dropna(subset=["MAE"])
performance["is_naive"] = performance["Model"].str.contains("naive", case=False)

naive_rows = performance[performance["is_naive"]]
hybrid_rows = performance[performance["Model"].str.contains("hybrid", case=False)]
if naive_rows.empty or hybrid_rows.empty:
    st.error("The Naive or Hybrid model is missing from final_model_comparison.csv.")
    st.stop()

naive_mae = float(naive_rows.iloc[0]["MAE"])
hybrid_mae = float(hybrid_rows.iloc[0]["MAE"])
improvement = naive_mae - hybrid_mae
improvement_pct = improvement / naive_mae * 100 if naive_mae else 0.0

performance["vs_naive"] = performance["MAE"] - naive_mae
performance["beats_naive"] = performance.apply(
    lambda r: None if r["is_naive"] else bool(r["vs_naive"] < 0), axis=1
)

# Naive first, then the rest by MAE (plan requirement).
performance = (
    performance.sort_values(["is_naive", "MAE"], ascending=[False, True])
    .reset_index(drop=True)
)

hybrid_markets = None
if per_market is not None and {"Model", "beats_naive"}.issubset(per_market.columns):
    hybrid_pm = per_market[per_market["Model"].apply(normalize_model) == "hybrid"]
    if not hybrid_pm.empty:
        wins = hybrid_pm["beats_naive"].astype(str).str.strip().str.lower().eq("true").sum()
        hybrid_markets = (int(wins), len(hybrid_pm))


# ============================================================
# HEADER
# ============================================================

hero(
    "Model performance",
    "Do the models beat simply repeating last month's price?",
    "Test-year accuracy compared with the Naive baseline.",
    [
        ("Test year: Jul 2025 – Jun 2026", "#4F8FE8"),
        ("Forecasting: Jul 2026", "#E47769"),
        ("MAE in PHP/kg", "#20A89A"),
    ],
)

if improvement > 0:
    st.markdown(
        f'<div class="callout" style="--tone:{GOOD}">'
        f'<div class="callout-title">Hybrid MAE {hybrid_mae:.2f} vs naive {naive_mae:.2f}, a small improvement</div>'
        f'<div class="callout-copy">On average Hybrid misses the actual price by ₱{hybrid_mae:.2f}/kg, '
        f'₱{improvement:.2f} ({improvement_pct:.1f}%) less than Naive. Model settings were chosen on two '
        f'validation folds, never on the test year.</div></div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f'<div class="callout" style="--tone:{BAD}">'
        f'<div class="callout-title">Hybrid does not beat Naive on the test year</div>'
        f'<div class="callout-copy">Hybrid MAE ₱{hybrid_mae:.2f} vs Naive ₱{naive_mae:.2f}. '
        f'Model settings were chosen on two validation folds, never on the test year.</div></div>',
        unsafe_allow_html=True,
    )


# ============================================================
# KPI ROW
# ============================================================

k1, k2, k3, k4 = st.columns(4, gap="medium")
with k1:
    stat("Hybrid MAE", f"₱{hybrid_mae:.2f}", "per kg, test year", tone=GOOD)
with k2:
    stat("Naive MAE", f"₱{naive_mae:.2f}", "baseline", tone=BASE)
with k3:
    diff_color = GOOD if improvement > 0 else BAD
    stat("Improvement", f"₱{improvement:+.2f}", f"{improvement_pct:+.1f}% vs Naive",
         tone=diff_color, value_color=diff_color)
with k4:
    if hybrid_markets:
        wins, total = hybrid_markets
        stat("Markets Hybrid wins", f"{wins} of {total}", "lower MAE than Naive", tone="#9870D5")
    else:
        stat("Markets Hybrid wins", "—", "per-market file not found", tone="#9870D5")


# ============================================================
# TABLE + CHART
# ============================================================

section(
    "Model comparison",
    "Naive is listed first as the reference; the rest are ordered by MAE (lower is better).",
    tone="#4F8FE8",
)

table_col, chart_col = st.columns([1.1, 1], gap="large")

with table_col:
    shown = ["Model", "MAE"] + ([mape_column] if mape_column else []) + ["RMSE", "R2", "vs_naive", "beats_naive"]
    shown = [c for c in shown if c in performance.columns]
    column_config = {
        "Model": st.column_config.TextColumn("Model"),
        "MAE": st.column_config.NumberColumn("MAE (PHP/kg)", format="₱%.2f"),
        "RMSE": st.column_config.NumberColumn("RMSE (PHP/kg)", format="₱%.2f"),
        "R2": st.column_config.NumberColumn("R²", format="%.3f"),
        "vs_naive": st.column_config.NumberColumn(
            "vs Naive", format="%+.2f", help="MAE minus Naive MAE. Negative = better than Naive."
        ),
        "beats_naive": st.column_config.CheckboxColumn("Beats Naive"),
    }
    if mape_column:
        column_config[mape_column] = st.column_config.NumberColumn("MAPE (%)", format="%.1f%%")

    st.dataframe(
        performance[shown],
        use_container_width=True,
        hide_index=True,
        column_config=column_config,
    )

with chart_col:
    chart = performance.sort_values("MAE", ascending=False)
    colors = [
        BASE if naive else (GOOD if diff < 0 else BAD)
        for naive, diff in zip(chart["is_naive"], chart["vs_naive"])
    ]
    fig = go.Figure(
        go.Bar(
            x=chart["MAE"],
            y=chart["Model"],
            orientation="h",
            marker_color=colors,
            text=[f"₱{v:.2f}" for v in chart["MAE"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>MAE ₱%{x:.2f}/kg<extra></extra>",
        )
    )
    fig.add_vline(
        x=naive_mae, line_dash="dash", line_color=BASE,
        annotation_text=f"Naive ₱{naive_mae:.2f}", annotation_position="top",
    )
    fig.update_layout(
        height=max(260, 70 + 52 * len(chart)),
        xaxis=dict(title="MAE (PHP/kg)", range=[0, chart["MAE"].max() * 1.18]),
        yaxis_title="",
        margin=dict(l=5, r=20, t=30, b=10),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.markdown(
        f'<span style="color:{GOOD}">■</span> beats Naive &nbsp; '
        f'<span style="color:{BAD}">■</span> worse than Naive &nbsp; '
        f'<span style="color:{BASE}">■</span> Naive baseline',
        unsafe_allow_html=True,
    )


# ============================================================
# MODEL VERDICT CARDS (built from the data, not hard-coded)
# ============================================================

section("Verdict per model", "Each card compares one model's test MAE with Naive.", tone="#9870D5")

ranked = performance.sort_values("MAE").reset_index(drop=True)
cols = st.columns(3, gap="medium")
for i, r in ranked.iterrows():
    if r["is_naive"]:
        tone, badge_text, diff_text = BASE, "Baseline", "Reference for every other model"
    elif r["vs_naive"] < 0:
        tone, badge_text = GOOD, "Beats Naive"
        diff_text = f"₱{abs(r['vs_naive']):.2f} lower error than Naive"
    else:
        tone, badge_text = BAD, "Does not beat Naive"
        diff_text = f"₱{r['vs_naive']:.2f} higher error than Naive"

    with cols[i % 3]:
        st.markdown(
            f'<div class="mcard" style="--tone:{tone}">'
            f'<div class="mcard-top"><span class="mcard-rank">#{i + 1} lowest MAE</span>'
            f'<span class="badge" style="background:{tone}">{badge_text}</span></div>'
            f'<div class="mcard-title">{r["Model"]}</div>'
            f'<div class="mcard-mae">₱{r["MAE"]:.2f}<span> /kg MAE</span></div>'
            f'<div class="mcard-diff" style="color:{tone}">{diff_text}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ============================================================
# EXISTING FIGURES
# ============================================================

section(
    "Evaluation figures",
    "Visual summaries from the held-out test-period evaluation.",
    tone="#C99A3C",
)

fig_col1, fig_col2 = st.columns(2, gap="large")

with fig_col1:
    st.markdown("**Actual vs. predicted prices**")
    actual_pred_path = find_figure("results_actual_vs_pred.png")
    if actual_pred_path:
        st.image(
            str(actual_pred_path),
            caption="Actual and predicted tomato prices during the test year.",
            use_container_width=True,
        )
    else:
        st.warning(
            "results_actual_vs_pred.png was not found in app/assets/ "
            "or reports/figures/."
        )

with fig_col2:
    st.markdown("**MAE by market**")
    heatmap_path = find_figure("results_per_market_mae_heatmap.png")
    if heatmap_path:
        st.image(
            str(heatmap_path),
            caption="Test-period mean absolute error by market and model.",
            use_container_width=True,
        )
    else:
        st.warning(
            "results_per_market_mae_heatmap.png was not found in app/assets/ "
            "or reports/figures/."
        )


# ============================================================
# METRIC DEFINITIONS
# ============================================================

with st.expander("How to read these metrics"):
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            "**MAE (main measure)** – average size of the error in PHP/kg. Lower is better.\n\n"
            "**MAPE** – the same error as a percent of the actual price. Lower is better.\n\n"
            "**RMSE** – like MAE, but big misses count more. Lower is better."
        )
    with c2:
        st.markdown(
            "**R²** – how much of the price movement the model explains. Higher is better; "
            "shown on this page only.\n\n"
            "**Naive** – next month's price = last month's price. A model is only useful "
            "if it beats this."
        )

st.caption(
    "Source: reports/tables/final_model_comparison.csv and final_per_market_comparison.csv. "
    "Settings were chosen on two validation folds, never on the test year."
)