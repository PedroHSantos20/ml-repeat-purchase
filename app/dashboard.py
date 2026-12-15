"""Repeat-purchase targeting dashboard.

Run from the project root:  uv run streamlit run app/dashboard.py
Needs the files written by Notebook 04 (holdout and test predictions).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import f1_score, roc_auc_score

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "preprocessed"
SUBMISSION_DIR = PROJECT_ROOT / "data" / "submissions"
HOLDOUT_PATH = PROCESSED_DIR / "holdout_predictions.csv"
TEST_PATH = PROCESSED_DIR / "test_predictions.csv"
TRAIN_PATH = PROCESSED_DIR / "train_clean.parquet"
TEST_DATA_PATH = PROCESSED_DIR / "test_clean.parquet"
LOG_PATH = SUBMISSION_DIR / "submission_log.csv"

# ---------------------------------------------------------------- theme (same as the notebooks)
BURGUNDY, ORANGE, INK = "#801333", "#ff8600", "#1d212a"
PURPLE, GREY, GRID = "#35193e", "#9a9a9a", "#eeeeee"
FONT = "Inter, Arial, sans-serif"

st.set_page_config(page_title="Repeat purchase targeting", page_icon="🎯", layout="wide")
st.markdown(f"""
<style>
  html, body, [class*="css"] {{ font-family: {FONT}; color: {INK}; }}
  .block-container {{ padding-top: 2rem; max-width: 1250px; }}
  .kpi {{ background:#fff; border:1px solid #e6e6e6; border-left:4px solid {BURGUNDY}; border-radius:6px;
          padding:0.75rem 0.9rem; margin-bottom:0.6rem; height:118px; }}
  .kpi-label {{ font-size:0.8rem; color:#555; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
  .kpi-value {{ font-size:1.75rem; font-weight:600; color:{INK}; line-height:1.25; margin-top:0.2rem; }}
  .kpi-sub {{ font-size:0.78rem; color:#777; margin-top:0.15rem; }}
  div[data-testid="stMetric"] {{ background: #fff; border: 1px solid #e6e6e6; border-left: 4px solid {BURGUNDY};
      border-radius: 6px; padding: 0.7rem 0.9rem; }}
  div[data-testid="stMetricLabel"] p {{ font-size: 0.82rem; color: #555; }}
  h1, h2, h3 {{ color: {INK}; letter-spacing: -0.01em; }}
  .note {{ color: #555; font-size: 0.9rem; }}
</style>
""", unsafe_allow_html=True)


def kpi(col, label, value, delta=None, help=None, delta_color=None):
    """KPI card in the project style: label, value and a grey context line."""
    tip = f" title=\"{help}\"" if help else ""
    sub = f"<div class='kpi-sub'>{delta}</div>" if delta else "<div class='kpi-sub'>&nbsp;</div>"
    col.markdown(f"<div class='kpi'{tip}><div class='kpi-label'>{label}{' ⓘ' if help else ''}</div>"
                 f"<div class='kpi-value'>{value}</div>{sub}</div>", unsafe_allow_html=True)


def style(fig, height=430):
    """Apply the project chart style."""
    fig.update_layout(
        template="plotly_white", height=height, font=dict(family=FONT, size=13, color=INK),
        margin=dict(l=60, r=30, t=50, b=55), legend=dict(bgcolor="rgba(0,0,0,0)"),
        title=dict(x=0, xanchor="left", font=dict(size=16)),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#cccccc", ticks="outside")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor="#cccccc", ticks="outside")
    return fig


# ---------------------------------------------------------------- data
@st.cache_data
def load_holdout():
    """Holdout probabilities of every model, one row per purchase and model."""
    data = pd.read_csv(HOLDOUT_PATH, parse_dates=["purchase_date"])
    values = pd.read_parquet(TRAIN_PATH, columns=["ID", "Total a Pagar", "Total Liquido", "Custo",
                                                  "prior_mean_purchase_value"])
    return data, values


@st.cache_data
def load_test():
    """Test probabilities of the chosen model, with purchase values."""
    data = pd.read_csv(TEST_PATH, parse_dates=["purchase_date"])
    values = pd.read_parquet(TEST_DATA_PATH, columns=["ID", "Total a Pagar", "prior_mean_purchase_value",
                                                      "prior_purchase_count", "days_since_previous_purchase"])
    return data.merge(values, on="ID", how="left", validate="one_to_one")


missing = [p.name for p in (HOLDOUT_PATH, TRAIN_PATH) if not p.is_file()]
if missing:
    st.error(f"Missing {', '.join(missing)}. Run Notebooks 02 to 04 first.")
    st.stop()

predictions, purchase_values = load_holdout()
wide = predictions.pivot(index="ID", columns="model", values="predicted_probability")
purchases = (predictions.drop_duplicates("ID").set_index("ID")
             [["customer_id", "purchase_date", "seen", "actual_repeat"]].loc[wide.index])
purchases = purchases.join(purchase_values.set_index("ID"))
thresholds = predictions.drop_duplicates("model").set_index("model")["threshold"]
roles = predictions.drop_duplicates("model").set_index("model")["role"]
CHOSEN = roles[roles == "chosen"].index[0]
REFERENCE = roles[roles == "reference"].index[0]

# Value of one repeat purchase: the customer's own average, else the median purchase
median_purchase = float(purchases["Total a Pagar"].median())
purchases["repeat_value"] = purchases["prior_mean_purchase_value"].fillna(median_purchase)
margin_data = ((purchases["Total Liquido"] - purchases["Custo"]) / purchases["Total Liquido"]).clip(0, 1)
DEFAULT_MARGIN = float(np.nanmedian(margin_data))


# ---------------------------------------------------------------- metrics
def top_mask(score, share):
    """Weights of the rows inside the top `share` of the list (ties split evenly)."""
    score = np.asarray(score, float)
    k = share * len(score)
    weights = np.zeros(len(score))
    if k <= 0:
        return weights
    cutoff = np.sort(score)[::-1][int(np.ceil(k)) - 1]
    above, tied = score > cutoff, score == cutoff
    weights[above] = 1.0
    weights[tied] = (k - above.sum()) / tied.sum()
    return weights


def list_metrics(target, score, share):
    """Contacts, targets found, capture, precision and lift for one list size."""
    target = np.asarray(target, float)
    w = top_mask(score, share)
    contacted, found = w.sum(), (w * target).sum()
    capture = found / target.sum() if target.sum() else np.nan
    return {
        "contacted": contacted, "found": found, "capture": capture,
        "precision": found / contacted if contacted else np.nan,
        "lift": capture / share if share else np.nan,
        "perfect": min(share / target.mean(), 1.0) if target.mean() else np.nan,
        "weights": w,
    }


def gains(target, score, steps=100):
    shares = np.linspace(0, 1, steps + 1)
    return shares, np.array([list_metrics(target, score, s)["capture"] if s else 0 for s in shares])


# ---------------------------------------------------------------- sidebar
st.sidebar.markdown("### Controls")
framing = st.sidebar.radio(
    "Who to look for", ["Likely to repeat", "At risk of not repeating"],
    help="Likely to repeat: the list starts at the highest probability (cross-sell, loyalty). "
         "At risk: the list starts at the lowest probability (retention calls).")
model_names = [CHOSEN] + sorted(m for m in wide.columns if m != CHOSEN)
model = st.sidebar.selectbox("Model", model_names, index=0,
                             help=f"{CHOSEN} is the model chosen in Notebook 04.")
segment = st.sidebar.radio("Customers", ["All", "Known", "New"], horizontal=True,
                           help="Known: the customer was already in the development data.")
share = st.sidebar.slider("List size (share of purchases contacted)", 5, 100, 20, 5,
                          format="%d%%") / 100
st.sidebar.markdown("---")
st.sidebar.caption("Scores come from the holdout period (Jan 2024 – Feb 2025), "
                   "which played no part in choosing the model.")

mask = np.ones(len(purchases), bool)
if segment == "Known":
    mask = purchases["seen"].to_numpy()
elif segment == "New":
    mask = ~purchases["seen"].to_numpy()

p = wide[model].to_numpy()[mask]
y = purchases["actual_repeat"].to_numpy()[mask]
at_risk = framing.startswith("At risk")
target = 1 - y if at_risk else y
score = 1 - p if at_risk else p
target_word = "non-repeats" if at_risk else "repeats"
m = list_metrics(target, score, share)

# ---------------------------------------------------------------- header
st.title("Repeat purchase targeting")
st.markdown(
    f"<p class='note'>Which purchases will be followed by another one within 90 days? "
    f"The models from Notebook 04 rank every purchase by that probability. This app turns the ranking "
    f"into contact lists and estimates what a list is worth. Chosen model: <b>{CHOSEN}</b>.</p>",
    unsafe_allow_html=True)

tab_overview, tab_target, tab_money, tab_list, tab_trust = st.tabs(
    ["Overview", "Targeting simulator", "Campaign economics", "Next campaign list", "Can we trust it?"])

# ================================================================ overview
with tab_overview:
    y_all = purchases["actual_repeat"].to_numpy()
    p_chosen = wide[CHOSEN].to_numpy()
    f1 = f1_score(y_all, p_chosen >= thresholds[CHOSEN])
    baseline = 2 * y_all.mean() / (1 + y_all.mean())
    top10 = list_metrics(y_all, p_chosen, 0.10)
    kaggle = None
    if LOG_PATH.is_file():
        log = pd.read_csv(LOG_PATH)
        scored = log.loc[(log["model"] == CHOSEN) & log["public_score"].notna()]
        kaggle = float(scored["public_score"].iloc[-1]) if len(scored) else None

    c = st.columns(5)
    kpi(c[0], "Holdout F1", f"{f1:.3f}", f"always-repeat: {baseline:.3f}",
                help=f"F1 at the fixed threshold {thresholds[CHOSEN]:.2f}. Always predicting a repeat gives {baseline:.3f}.")
    kpi(c[1], "ROC-AUC", f"{roc_auc_score(y_all, p_chosen):.3f}", "random ranking: 0.500",
                help="Chance that a random repeat is ranked above a random non-repeat.")
    kpi(c[2], "Top 10% precision", f"{top10['precision']:.1%}", f"lift {top10['lift']:.2f}×",
                help="Share of the top 10% of the list that did buy again within 90 days.")
    kpi(c[3], "Repeat rate", f"{y_all.mean():.1%}", f"{len(y_all):,} holdout purchases", help="Share of holdout purchases followed by another one.")
    kpi(c[4], "Kaggle public score", f"{kaggle:.5f}" if kaggle else "—", "latest Extra Trees submission" if kaggle else "not recorded yet",
                help="From data/submissions/submission_log.csv.")

    left, right = st.columns([1.15, 1])
    with left:
        shares, curve = gains(y_all, p_chosen)
        shares_r, curve_r = gains(1 - y_all, 1 - p_chosen)
        fig = go.Figure()
        fig.add_scatter(x=shares, y=shares, name="Random list", line=dict(color="#cccccc", dash="dash"))
        fig.add_scatter(x=shares, y=curve, name="Likely to repeat", line=dict(color=BURGUNDY, width=3))
        fig.add_scatter(x=shares_r, y=curve_r, name="At risk", line=dict(color=ORANGE, width=3))
        fig.update_layout(title=f"How fast each list finds its targets ({CHOSEN}, holdout)",
                          xaxis_title="Share of purchases contacted", yaxis_title="Share of targets found",
                          xaxis_tickformat=".0%", yaxis_tickformat=".0%")
        st.plotly_chart(style(fig), width="stretch")
    with right:
        st.markdown("#### How to read this app")
        st.markdown(
            "- **Targeting simulator:** pick a list size and see how many repeats (or non-repeats) it finds.\n"
            "- **Campaign economics:** add a cost per contact and a response rate to find the most profitable list size.\n"
            "- **Next campaign list:** the ranked test-period purchases, ready to download.\n"
            "- **Can we trust it?:** where the probabilities are reliable and where they are not.\n\n"
            "All controls are in the sidebar. Numbers are on the holdout, so they show what the model "
            "would have achieved on purchases it never saw.")
        st.info("A high probability means the customer is likely to buy again, not that a campaign "
                "will cause it. The economics tab treats the campaign effect as an explicit assumption.")

# ================================================================ targeting simulator
with tab_target:
    c = st.columns(5)
    kpi(c[0], "Purchases contacted", f"{m['contacted']:,.0f}", f"{share:.0%} of {len(target):,}")
    kpi(c[1], f"{target_word.capitalize()} found", f"{m['found']:,.0f}", f"of {target.sum():,.0f}")
    kpi(c[2], "Capture rate", f"{m['capture']:.1%}", f"perfect list: {m['perfect']:.1%}", delta_color="off")
    kpi(c[3], "Precision", f"{m['precision']:.1%}", f"base rate {target.mean():.1%}", delta_color="off")
    kpi(c[4], "Lift", f"{m['lift']:.2f}×", f"max {1 / target.mean():.2f}×", delta_color="off",
                help="How many times better than a random list of the same size.")

    left, right = st.columns([1.3, 1])
    with left:
        shares, curve = gains(target, score)
        perfect = np.minimum(shares / target.mean(), 1)
        fig = go.Figure()
        fig.add_scatter(x=shares, y=perfect, name="Perfect list", line=dict(color=GREY, dash="dot"))
        fig.add_scatter(x=shares, y=shares, name="Random list", line=dict(color="#cccccc", dash="dash"))
        fig.add_scatter(x=shares, y=curve, name=model,
                        line=dict(color=ORANGE if at_risk else BURGUNDY, width=3),
                        hovertemplate="Top %{x:.0%}<br>Found %{y:.1%}<extra></extra>")
        fig.add_scatter(x=[share], y=[m["capture"]], mode="markers", name="Your list",
                        marker=dict(size=14, color=INK, symbol="diamond"))
        fig.update_layout(title=f"Gains curve: {framing.lower()} ({segment.lower()} customers)",
                          xaxis_title="Share of purchases contacted", yaxis_title=f"Share of {target_word} found",
                          xaxis_tickformat=".0%", yaxis_tickformat=".0%", yaxis_range=[0, 1.02])
        st.plotly_chart(style(fig, 460), width="stretch")
    with right:
        # Ten equal groups from the top of the list
        order = np.argsort(-score, kind="stable")
        groups = np.array_split(order, 10)
        deciles = pd.DataFrame({
            "group": [f"{10 * i}–{10 * (i + 1)}%" for i in range(10)],
            "purchases": [len(g) for g in groups],
            f"{target_word} share": [target[g].mean() for g in groups],
            "lift": [target[g].mean() / target.mean() for g in groups],
        })
        st.markdown(f"#### {target_word.capitalize()} by tenth of the list")
        st.dataframe(deciles.style.format({f"{target_word} share": "{:.1%}", "lift": "{:.2f}×"})
                     .background_gradient(subset=["lift"], cmap="RdPu"), hide_index=True,
                     width="stretch", height=390)

    # All models at the chosen list size
    rows = []
    for name in wide.columns:
        q = wide[name].to_numpy()[mask]
        r = list_metrics(target, 1 - q if at_risk else q, share)
        rows.append({"model": name, "capture": r["capture"], "precision": r["precision"],
                     "roc_auc": roc_auc_score(y, q) if 0 < y.mean() < 1 else np.nan})
    board = pd.DataFrame(rows).sort_values("capture")
    colours = [BURGUNDY if n == model else (PURPLE if n == REFERENCE else "#d6d6d6") for n in board["model"]]
    fig = go.Figure(go.Bar(x=board["capture"], y=board["model"], orientation="h", marker_color=colours,
                           hovertemplate="%{y}<br>Found %{x:.1%}<extra></extra>"))
    fig.add_vline(x=share, line=dict(color=GREY, dash="dash"), annotation_text="random list")
    fig.update_layout(title=f"Share of {target_word} found at {share:.0%} of the list, every model",
                      xaxis_tickformat=".0%", xaxis_title=f"Share of {target_word} found")
    st.plotly_chart(style(fig, 520), width="stretch")
    st.caption(f"Burgundy: selected model; purple: {REFERENCE} (reference). The 95% customer-bootstrap ranges in Notebook 05 are about ±3 points at 20% of the list for "
               "repeats and ±5 points for non-repeats, wider than most gaps between models here.")

# ================================================================ campaign economics
with tab_money:
    st.markdown(
        "<p class='note'>A campaign earns money only on the customers whose behaviour it changes. "
        "The <b>response rate</b> is that share among the targets the list reaches; it is an assumption, "
        "not something the model measures. Values use each customer's average past purchase "
        "(the median purchase for customers with no history).</p>", unsafe_allow_html=True)
    c = st.columns(3)
    cost = c[0].number_input("Cost per contact (€)", 0.0, 500.0, 5.0, 0.5)
    response = c[1].number_input("Response rate among targets reached (%)", 0.0, 100.0, 10.0, 1.0) / 100
    margin = c[2].number_input("Gross margin on a purchase (%)", 0.0, 100.0,
                               float(round(100 * DEFAULT_MARGIN)), 1.0,
                               help="Default: median of (net total − cost) / net total in the data.") / 100

    value = purchases["repeat_value"].to_numpy()[mask]
    shares = np.linspace(0.01, 1, 100)
    rows = []
    for s in shares:
        w = top_mask(score, s)
        gain = response * margin * (w * target * value).sum()
        spend = cost * w.sum()
        rows.append({"share": s, "contacts": w.sum(), "gain": gain, "spend": spend, "profit": gain - spend})
    econ = pd.DataFrame(rows)
    best = econ.loc[econ["profit"].idxmax()]
    here = econ.iloc[(econ["share"] - share).abs().argmin()]
    avg_value = float(np.mean(value[target == 1])) if target.sum() else 0.0
    breakeven = cost / (response * margin * avg_value) if response * margin * avg_value else np.nan

    # A random list of the same size finds targets at the base rate
    random_gain = response * margin * (target * value).sum() * here["share"]
    k = st.columns(5)
    kpi(k[4], "Gain over a random list", f"€{here['gain'] - random_gain:,.0f}",
                help="Extra value from using the model's order instead of contacting the same number at random.")
    kpi(k[0], f"Profit at {share:.0%} of the list", f"€{here['profit']:,.0f}",
                f"{here['contacts']:,.0f} contacts")
    kpi(k[1], "Most profitable list size", f"{best['share']:.0%}", f"€{best['profit']:,.0f}")
    kpi(k[2], "Average value of a target", f"€{avg_value:,.0f}", "past average purchase", delta_color="off")
    kpi(k[3], "Break-even precision", f"{breakeven:.1%}" if np.isfinite(breakeven) else "n/a",
                help="A list must contain at least this share of targets to pay for its contacts.")

    fig = go.Figure()
    fig.add_scatter(x=econ["share"], y=econ["gain"], name="Value generated", line=dict(color=BURGUNDY, width=3))
    fig.add_scatter(x=econ["share"], y=econ["spend"], name="Contact cost", line=dict(color=GREY, dash="dash"))
    fig.add_scatter(x=econ["share"], y=econ["profit"], name="Profit", line=dict(color=ORANGE, width=3),
                    fill="tozeroy", fillcolor="rgba(255,134,0,0.08)")
    fig.add_vline(x=best["share"], line=dict(color=INK, dash="dot"),
                  annotation_text=f"best: {best['share']:.0%}", annotation_position="top")
    fig.update_layout(title=f"Expected campaign result by list size ({framing.lower()}, {model})",
                      xaxis_title="Share of purchases contacted", yaxis_title="€ on the holdout period",
                      xaxis_tickformat=".0%")
    st.plotly_chart(style(fig, 460), width="stretch")
    st.caption("Holdout period: 835 purchases over about 14 months. Change the inputs to see how sensitive "
               "the best list size is; when the profit curve is flat, a smaller list gives almost the same result "
               "for fewer contacts.")

# ================================================================ next campaign list
with tab_list:
    if not TEST_PATH.is_file():
        st.warning("test_predictions.csv not found. Run Notebook 04 to create it.")
    else:
        test = load_test()
        test_score = 1 - test["predicted_probability"] if at_risk else test["predicted_probability"]
        test_mask = np.ones(len(test), bool)
        if segment == "Known":
            test_mask = test["seen"].to_numpy()
        elif segment == "New":
            test_mask = ~test["seen"].to_numpy()
        view = test.loc[test_mask].assign(score=test_score[test_mask]).sort_values("score", ascending=False)
        n = int(np.ceil(share * len(view)))
        chosen_rows = view.head(n)

        k = st.columns(4)
        kpi(k[0], "Purchases on the list", f"{n:,}", f"{share:.0%} of {len(view):,}")
        kpi(k[1], "Customers on the list", f"{chosen_rows['customer_id'].nunique():,}")
        kpi(k[2], "Expected " + target_word, f"{(chosen_rows['score']).sum():,.0f}",
                    help="Sum of the probabilities. Notebook 05 found mid-range probabilities "
                         "(0.60–0.75) about 10 points too low, so this is a cautious estimate.")
        kpi(k[3], "Lowest probability on the list" if not at_risk else "Highest probability on the list",
                    f"{chosen_rows['predicted_probability'].min() if not at_risk else chosen_rows['predicted_probability'].max():.2f}")

        table = chosen_rows[["ID", "customer_id", "purchase_date", "seen", "predicted_probability",
                             "prior_purchase_count", "days_since_previous_purchase", "Total a Pagar"]].rename(columns={
            "seen": "known customer", "predicted_probability": "probability of repeat",
            "prior_purchase_count": "past purchases", "days_since_previous_purchase": "days since last purchase",
            "Total a Pagar": "purchase value (€)"})
        table["days since last purchase"] = table["days since last purchase"].round().astype("Int64")
        st.dataframe(table.style.format({"probability of repeat": "{:.2f}", "purchase value (€)": "€{:,.0f}",
                                         "purchase_date": lambda d: d.strftime("%Y-%m-%d")})
                     .bar(subset=["probability of repeat"], color="#e8b9c6", vmin=0, vmax=1),
                     hide_index=True, width="stretch", height=460)
        st.download_button("Download this list (CSV)", table.to_csv(index=False).encode("utf-8"),
                           file_name=f"campaign_list_{'at_risk' if at_risk else 'repeat'}_{int(share * 100)}pct.csv",
                           mime="text/csv")
        st.caption(f"Test-period purchases scored by {CHOSEN} refitted on all labelled data. "
                   "The model selector in the sidebar does not apply here.")

# ================================================================ trust
with tab_trust:
    y_all = purchases["actual_repeat"].to_numpy()
    q = wide[model].to_numpy()
    order = np.argsort(-q, kind="stable")
    groups = np.array_split(order, 10)
    cal = pd.DataFrame({"predicted": [q[g].mean() for g in groups], "actual": [y_all[g].mean() for g in groups]})
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], name="Perfect calibration", line=dict(color="#cccccc", dash="dash"))
        fig.add_scatter(x=cal["predicted"], y=cal["actual"], mode="markers+lines", name=model,
                        marker=dict(size=10, color=BURGUNDY), line=dict(color=BURGUNDY),
                        hovertemplate="Predicted %{x:.2f}<br>Actual %{y:.2f}<extra></extra>")
        fig.update_layout(title=f"Do the probabilities hold? ({model}, tenths of the list)",
                          xaxis_title="Mean predicted probability", yaxis_title="Actual repeat share",
                          xaxis_range=[0, 1], yaxis_range=[0, 1])
        st.plotly_chart(style(fig, 440), width="stretch")
    with right:
        rows = []
        for name, seg in [("Known", purchases["seen"].to_numpy()), ("New", ~purchases["seen"].to_numpy())]:
            rows.append({"customers": name, "purchases": int(seg.sum()), "repeat rate": y_all[seg].mean(),
                         "ROC-AUC": roc_auc_score(y_all[seg], q[seg]),
                         "F1 at threshold": f1_score(y_all[seg], q[seg] >= thresholds[model])})
        seg_table = pd.DataFrame(rows)
        fig = go.Figure(go.Bar(x=seg_table["customers"], y=seg_table["ROC-AUC"], marker_color=[BURGUNDY, ORANGE],
                               text=[f"{v:.3f}" for v in seg_table["ROC-AUC"]], textposition="outside"))
        fig.update_layout(title="Ranking quality: known vs new customers", yaxis_title="ROC-AUC",
                          yaxis_range=[0.5, 0.9])
        fig.add_hline(y=0.5, line=dict(color=GREY, dash="dash"), annotation_text="random ranking")
        st.plotly_chart(style(fig, 440), width="stretch")
    st.dataframe(seg_table.style.format({"repeat rate": "{:.1%}", "ROC-AUC": "{:.3f}", "F1 at threshold": "{:.3f}"}),
                 hide_index=True, width="stretch")
    st.markdown(
        "**What to keep in mind**\n"
        "- The top and bottom of the list are reliable; probabilities in the middle (about 0.60–0.75) were "
        "9–13 points too low on the holdout, so expected counts are on the cautious side.\n"
        "- New customers (about 9% of purchases) are ranked clearly worse: they have little or no history.\n"
        "- All 17 models order the list almost equally well; the differences are within the bootstrap noise "
        "(Notebook 05).\n"
        "- Customer tenure in the test set differs from the holdout (PSI 0.46, Notebook 04), a risk for the "
        "test-period list.\n"
        "- The model predicts who buys again; it does not measure what a campaign adds.")
