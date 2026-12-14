from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

HERE = Path(__file__).parent
st.set_page_config(page_title="Biomass Pyrolysis Yield Predictor", page_icon="🔥", layout="wide")

NAMES = {"Solid phase": "Solid (char)", "Liquid phase": "Liquid (bio-oil)", "Gas phase": "Gas"}
# first three slots of a colour-blind-checked categorical palette, always in this order
COLORS = {"Solid phase": "#257de0", "Liquid phase": "#f47230", "Gas phase": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e8eaee"
# label, unit, step
INPUTS = {
    "M": ("Moisture", "wt%", 0.1), "Ash": ("Ash", "wt%", 0.1), "VM": ("Volatile matter", "wt%", 0.1), "FC": ("Fixed carbon", "wt%", 0.1),
    "C": ("Carbon", "wt%", 0.1), "H": ("Hydrogen", "wt%", 0.1), "O": ("Oxygen", "wt%", 0.1), "N": ("Nitrogen", "wt%", 0.05),
    "PS": ("Particle size", "mm", 0.05), "FT": ("Final pyrolysis temperature", "°C", 10.0),
    "HR": ("Heating rate", "°C/min", 5.0), "FR": ("Carrier gas flow rate", "mL/min", 10.0),
}

st.markdown(
    """
<style>
.block-container {padding-top: 4.2rem; max-width: 1250px;}
#MainMenu, footer {visibility: hidden;}
.hero {background: linear-gradient(120deg, #0e3d7e 0%, #257de0 62%, #00b894 135%); color: #fff;
       padding: 2.1rem 2.4rem; border-radius: 20px; margin-bottom: 1.4rem; box-shadow: 0 8px 24px rgba(14,61,126,.22);}
.hero .t {font-size: 2.4rem; font-weight: 800; line-height: 1.15; letter-spacing: -.01em; margin: 0 0 .5rem;}
.hero .s {color: #e3eefc; max-width: 46rem; font-size: 1.08rem; margin: 0 0 1.1rem;}
.pill {display: inline-block; background: rgba(255,255,255,.15); border: 1px solid rgba(255,255,255,.32);
       padding: .22rem .8rem; border-radius: 99px; margin: 0 .45rem .3rem 0; font-size: .86rem; font-weight: 600;}
.kpi {background: #fff; border: 1px solid #e6e8ec; border-left: 7px solid var(--c); border-radius: 14px;
      padding: 1rem 1.2rem; box-shadow: 0 1px 4px rgba(16,24,40,.07); height: 100%;}
.kpi .l {color: #666; font-size: .86rem; font-weight: 600; text-transform: uppercase; letter-spacing: .04em;}
.kpi .v {font-size: 2.35rem; font-weight: 800; color: #191919; line-height: 1.15;}
.kpi .u {font-size: 1rem; color: #666; font-weight: 600; margin-left: .25rem;}
.kpi .n {color: #888; font-size: .8rem; margin-top: .15rem;}
.facts {display: grid; grid-template-columns: 1fr 1fr; gap: .7rem .9rem;}
.fact .l {color: #777; font-size: .76rem; font-weight: 600; text-transform: uppercase; letter-spacing: .04em;}
.fact .v {color: #191919; font-weight: 700; font-size: 1rem;}
.chip {display: inline-block; padding: .18rem .65rem; border-radius: 99px; font-size: .85rem; font-weight: 700;}
.chip.ok {background: #e3f6ef; color: #0b6b4f;} .chip.bad {background: #fff0e0; color: #9a4a0a;}
h2 {font-weight: 800 !important; letter-spacing: -.01em; margin-top: 1.2rem !important;}
button[role="tab"] p {font-weight: 600; font-size: 1rem;}
section[data-testid="stSidebar"] {background: #f5f8fc; border-right: 1px solid #e3e8f0;}
</style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    art = joblib.load(HERE / "model_optimized.joblib")
    return art["pipeline"], art["features"], art["targets"]


@st.cache_data
def load_data():
    return pd.read_csv(HERE / "train.csv"), pd.read_csv(HERE / "test.csv")


model, FEATURES, TARGETS = load_model()
train, test = load_data()
lo, hi, med = train[FEATURES].min(), train[FEATURES].max(), train[FEATURES].median()


@st.cache_data
def evaluate():
    pred = model.predict(test[FEATURES])
    y = test[TARGETS].values
    table = pd.DataFrame(
        {
            "R²": [r2_score(y[:, i], pred[:, i]) for i in range(3)],
            "RMSE (wt%)": [np.sqrt(mean_squared_error(y[:, i], pred[:, i])) for i in range(3)],
            "MAE (wt%)": [mean_absolute_error(y[:, i], pred[:, i]) for i in range(3)],
            "Std of measured (wt%)": y.std(axis=0),
        },
        index=[NAMES[t] for t in TARGETS],
    )
    imp = permutation_importance(model, test[FEATURES], test[TARGETS], n_repeats=10, random_state=42,
                                 scoring="neg_root_mean_squared_error")
    imp = pd.Series(imp.importances_mean, index=FEATURES).sort_values()
    return pred, table, imp


test_pred, metrics, importance = evaluate()


def rgba(hex_color, a):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def style(fig, height):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Source Sans Pro, Segoe UI, sans-serif", size=13, color=INK),
        hoverlabel=dict(bgcolor="white", font_size=13), legend=dict(font=dict(color=INK)),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED))
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ------------------------------------------------------------------ sidebar inputs
def reset_inputs():
    for c in FEATURES:
        st.session_state[c] = float(med[c])


for c in FEATURES:
    st.session_state.setdefault(c, float(med[c]))

st.sidebar.markdown("## Process inputs")
st.sidebar.caption("Slider limits are the ranges seen in the training data.")
st.sidebar.button("Reset to typical values", on_click=reset_inputs, width="stretch")
values = {}
groups = [("Proximate analysis (as-received biomass)", ["M", "Ash", "VM", "FC"]),
          ("Ultimate analysis", ["C", "H", "O", "N"]),
          ("Operating conditions", ["PS", "FT", "HR", "FR"])]
for title, cols in groups:
    with st.sidebar.expander(title, expanded=True):
        for c in cols:
            label, unit, step = INPUTS[c]
            values[c] = st.slider(f"{label} ({unit})", float(lo[c]), float(hi[c]), step=step, key=c)

x = pd.DataFrame([values])[FEATURES]
prox, ult = x[["M", "Ash", "VM", "FC"]].sum(axis=1).iloc[0], x[["C", "H", "O", "N"]].sum(axis=1).iloc[0]

# ------------------------------------------------------------------ 1. introduction
st.markdown(
    f"""
<div class="hero">
  <div class="t">Biomass Pyrolysis Yield Predictor</div>
  <div class="s">Enter a feedstock and reactor conditions and get the predicted split between char, bio-oil and gas,
  from a machine-learning model trained on published laboratory runs.</div>
  <span class="pill">12 inputs</span><span class="pill">3 product yields</span>
  <span class="pill">Random Forest</span><span class="pill">{len(train) + len(test)} cleaned lab runs</span>
  <span class="pill">Test R² up to {metrics['R²'].max():.2f}</span>
</div>
    """,
    unsafe_allow_html=True,
)

st.header("1. About this tool")
c1, c2 = st.columns([3, 2], gap="large")
with c1:
    st.markdown(
        """
**Chemical engineering problem.** In pyrolysis, biomass is heated in the absence of oxygen and breaks down into
**char** (solid), **bio-oil** (condensable vapours) and **non-condensable gas**. The split depends on the feedstock
composition and on the operating conditions, and it decides whether a reactor is a char, bio-oil or syngas producer.
Mechanistic models need detailed kinetics for every feedstock; here a data-driven model learns the relationship from
published laboratory runs instead.

**System boundary.** A single pyrolysis reactor: biomass of known proximate and ultimate analysis goes in under a given
final temperature, heating rate, particle size and carrier-gas flow, and the three product yields (wt%, as reported
in the source studies) come out. Downstream upgrading, heat integration and economics are outside the scope.

**Key capabilities**
- Enter the feedstock analysis and operating conditions with the sliders on the left (units shown).
- Get the predicted **solid / liquid / gas yields** immediately.
- See how each yield responds to any input (sensitivity trends).
- Inspect how reliable the model is: parity and residual plots, error metrics and feature importance, with interpretation.
        """
    )
with c2:
    with st.container(border=True):
        st.markdown("**Model summary**")
        facts = [("Algorithm", "Random Forest (500 trees, tuned)"), ("Outputs", "Solid, liquid, gas yield (wt%)"),
                 ("Inputs", "12 (analysis + conditions)"), ("Mean test MAE", f"{metrics['MAE (wt%)'].mean():.1f} wt%"),
                 ("Training runs", str(len(train))), ("Test runs", str(len(test)))]
        st.markdown('<div class="facts">' + "".join(
            f'<div class="fact"><div class="l">{k}</div><div class="v">{v}</div></div>' for k, v in facts) + "</div>",
            unsafe_allow_html=True)
        st.caption("Data: 751-run biomass pyrolysis dataset (Kaggle: mustafakeser4/biomass-pyrolysis-data), "
                   "cleaned with duplicate removal, Z-score outlier removal and mean imputation.")

# ------------------------------------------------------------------ 2/3. prediction
st.header("2. Live model prediction")
pred = model.predict(x)[0]
cols = st.columns(4, gap="medium")
for col, t, v in zip(cols[:3], TARGETS, pred):
    col.markdown(f'<div class="kpi" style="--c:{COLORS[t]}"><div class="l">{NAMES[t]}</div>'
                 f'<div class="v">{v:.1f}<span class="u">wt%</span></div><div class="n">predicted yield</div></div>',
                 unsafe_allow_html=True)
cols[3].markdown(f'<div class="kpi" style="--c:#b8bec9"><div class="l">Sum of yields</div>'
                 f'<div class="v">{pred.sum():.1f}<span class="u">wt%</span></div>'
                 f'<div class="n">not forced to 100 %</div></div>', unsafe_allow_html=True)

st.write("")
left, right = st.columns([3, 2], gap="large")
with left:
    fig = go.Figure(go.Bar(
        x=[NAMES[t] for t in TARGETS], y=pred, marker_color=[COLORS[t] for t in TARGETS], width=0.5,
        text=[f"{v:.1f}" for v in pred], textposition="outside", cliponaxis=False,
        hovertemplate="%{x}: %{y:.1f} wt%<extra></extra>"))
    fig.update_yaxes(title="Yield (wt%)", range=[0, max(60, pred.max() + 10)])
    fig.update_layout(title=dict(text="Predicted product distribution", font=dict(size=15)))
    show(style(fig, 330))
with right:
    with st.container(border=True):
        st.markdown("**Input checks**")
        p_ok, u_ok = abs(prox - 100) <= 5, abs(ult - 100) <= 5
        st.markdown(
            f'Proximate (M + Ash + VM + FC): **{prox:.1f} wt%** <span class="chip {"ok" if p_ok else "bad"}">{"OK" if p_ok else "check"}</span>',
            unsafe_allow_html=True)
        st.markdown(
            f'Ultimate (C + H + O + N): **{ult:.1f} wt%** <span class="chip {"ok" if u_ok else "bad"}">{"OK" if u_ok else "check"}</span>',
            unsafe_allow_html=True)
        if not p_ok:
            st.warning("The proximate analysis does not add up to about 100 wt%. Check the feedstock data; the prediction is "
                       "still computed from the values entered.")
        if not u_ok:
            st.warning("The ultimate analysis (C + H + O + N) does not add up to about 100 wt%. Check the feedstock data.")
        if p_ok and u_ok:
            st.success("Both analyses close to 100 wt%.")
        st.caption("Typical error of the model on test runs: about ±5 wt% (see section 3). Treat predictions as estimates for "
                   "screening and trends, not as design values.")

# ------------------------------------------------------------------ 4. analysis
st.header("3. Engineering analysis and interpretation")
tab1, tab2, tab3, tab4 = st.tabs(["Sensitivity trends", "Model accuracy", "Feature importance", "Limitations"])

with tab1:
    var = st.selectbox("Input to vary (all other inputs stay at the sidebar values)", FEATURES, index=FEATURES.index("FT"),
                       format_func=lambda c: f"{INPUTS[c][0]} ({INPUTS[c][1]})")
    grid = np.linspace(lo[var], hi[var], 60)
    sweep = pd.concat([x] * len(grid), ignore_index=True)
    sweep[var] = grid
    sp = model.predict(sweep)
    fig = go.Figure()
    for i, t in enumerate(TARGETS):
        fig.add_trace(go.Scatter(x=grid, y=sp[:, i], name=NAMES[t], mode="lines", line=dict(width=2.5, color=COLORS[t]),
                                 hovertemplate="%{y:.1f} wt%<extra>" + NAMES[t] + "</extra>"))
    fig.add_trace(go.Scatter(x=[values[var]] * 2, y=[sp.min() - 1, sp.max() + 1], mode="lines", name="Current value",
                             line=dict(width=1.5, color="#888", dash="dash"), hoverinfo="skip"))
    fig.update_xaxes(title=f"{INPUTS[var][0]} ({INPUTS[var][1]})")
    fig.update_yaxes(title="Predicted yield (wt%)")
    fig.update_layout(hovermode="x unified", legend=dict(orientation="h", x=0.5, xanchor="center", y=1.12),
                      title=dict(text="Predicted yields versus the selected input", font=dict(size=15), y=0.97))
    show(style(fig, 420))

    d = sp[-1] - sp[0]
    peak = grid[sp[:, 1].argmax()]
    st.markdown(
        f"**Reading the curves.** Across the range of {INPUTS[var][0].lower()} in the training data, the predicted yield changes "
        f"by {d[0]:+.1f} wt% (char), {d[1]:+.1f} wt% (bio-oil) and {d[2]:+.1f} wt% (gas). "
        f"The bio-oil yield is highest at {peak:.4g} {INPUTS[var][1]}."
    )
    if var == "FT":
        st.markdown(
            """
**Temperature (the dominant variable).** Char falls and gas rises as temperature increases because more of the
biomass is devolatilised and because the primary vapours crack further into light gases at the higher end
(secondary tar cracking). Bio-oil therefore goes through a maximum: it is formed from primary
decomposition of cellulose and hemicellulose (roughly 250–400 °C) and lignin (broader, up to ~500 °C), then lost to
cracking when temperature or vapour residence time is too high. A maximum of bio-oil near 500–550 °C is the textbook
behaviour of fast pyrolysis, and the model reproduces it.
            """
        )
    elif var in ("VM", "FC", "Ash"):
        st.markdown(
            "**Proximate analysis.** Volatile matter is the fraction that can leave the particle as vapour or gas, so a higher VM "
            "points to lower char. Fixed carbon and ash stay behind largely as solid residue; ash minerals (K, Ca) also catalyse "
            "char-forming and cracking reactions, shifting yield from liquid to char and gas."
        )
    elif var in ("C", "H", "O", "N"):
        st.markdown(
            "**Ultimate analysis.** Oxygen-rich, hydrogen-rich feedstocks (carbohydrate-dominated) tend to give more volatiles and "
            "bio-oil; carbon-rich feedstocks (lignin, extractives, or already carbonised material) tend to leave more char. Nitrogen "
            "is high in protein-rich biomass such as algae, which pyrolyses differently from woody material."
        )
    else:
        st.markdown(
            "**Operating conditions.** Particle size, heating rate and carrier-gas flow act mainly through heat- and mass-transfer: "
            "larger particles heat more slowly (more char), higher heating rates favour vapours over char, and a higher sweep-gas "
            "flow shortens vapour residence time, limiting secondary cracking of bio-oil. In this dataset these effects are weak "
            "compared with temperature and composition, because the runs come from many different reactors."
        )
    st.caption("The curves are model responses, not measurements. Where training data are sparse, trends can be irregular.")

with tab2:
    st.markdown("**Performance on held-out test runs** (not used for training or tuning)")
    st.dataframe(metrics.style.format("{:.2f}"), width="stretch")
    fig = make_subplots(rows=2, cols=3, vertical_spacing=0.16, horizontal_spacing=0.07,
                        subplot_titles=[f"{NAMES[t]}: R² = {metrics.iloc[i]['R²']:.2f}" for i, t in enumerate(TARGETS)]
                        + [f"{NAMES[t]}: residuals" for t in TARGETS])
    for i, t in enumerate(TARGETS):
        yt, yp = test[t].values, test_pred[:, i]
        r = metrics.iloc[i]["RMSE (wt%)"]
        l, h = min(yt.min(), yp.min()) - 2, max(yt.max(), yp.max()) + 2
        k = i + 1
        fig.add_trace(go.Scatter(x=[l, h], y=[l - r, h - r], mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False), row=1, col=k)
        fig.add_trace(go.Scatter(x=[l, h], y=[l + r, h + r], mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=rgba(COLORS[t], 0.14), hoverinfo="skip", showlegend=False), row=1, col=k)
        fig.add_trace(go.Scatter(x=[l, h], y=[l, h], mode="lines", line=dict(color="#555", dash="dash", width=1),
                                 hoverinfo="skip", showlegend=False), row=1, col=k)
        fig.add_trace(go.Scatter(x=yt, y=yp, mode="markers", showlegend=False,
                                 marker=dict(size=7, color=COLORS[t], opacity=0.8, line=dict(width=1, color="white")),
                                 hovertemplate="Measured %{x:.1f}<br>Predicted %{y:.1f} wt%<extra></extra>"), row=1, col=k)
        fig.add_trace(go.Scatter(x=yp, y=yt - yp, mode="markers", showlegend=False,
                                 marker=dict(size=7, color=COLORS[t], opacity=0.8, line=dict(width=1, color="white")),
                                 hovertemplate="Predicted %{x:.1f}<br>Error %{y:+.1f} wt%<extra></extra>"), row=2, col=k)
        fig.add_hline(y=0, line_color="#555", line_width=1, row=2, col=k)
        fig.update_xaxes(range=[l, h], title_text="Measured (wt%)", row=1, col=k)
        fig.update_yaxes(range=[l, h], title_text="Predicted (wt%)", row=1, col=k)
        fig.update_xaxes(title_text="Predicted (wt%)", row=2, col=k)
        fig.update_yaxes(title_text="Measured − predicted (wt%)", row=2, col=k)
    fig.update_annotations(font=dict(size=13, color=INK))
    show(style(fig, 660))
    st.caption("Top row: parity plots, dashed line = perfect prediction, shaded band = ±RMSE. Bottom row: residuals.")

    m = metrics
    res = test[TARGETS].values - test_pred
    m_res = res.mean(axis=0)
    thirds = np.quantile(test_pred[:, 0], [0, 1 / 3, 2 / 3, 1])
    lowT = np.sqrt((res[(test_pred[:, 0] >= thirds[0]) & (test_pred[:, 0] <= thirds[1]), 0] ** 2).mean())
    highT = np.sqrt((res[(test_pred[:, 0] >= thirds[2]) & (test_pred[:, 0] <= thirds[3]), 0] ** 2).mean())
    best = m["R²"].idxmax(); worst = m["R²"].idxmin()
    st.markdown(
        f"""
**What the numbers mean physically**
- **RMSE / MAE** are in wt% of feed. The model is typically off by about {m['MAE (wt%)'].mean():.1f} wt% (MAE) and
  {m['RMSE (wt%)'].mean():.1f} wt% (RMSE) on test runs, compared with a spread (standard deviation) of
  {m['Std of measured (wt%)'].mean():.1f} wt% in the measured yields. For a reactor producing 40 wt% bio-oil this means a
  typical uncertainty of a few percentage points of feed mass.
- **R²** shows the share of yield variance explained. The best explained product is **{best}** (R² = {m.loc[best, 'R²']:.2f}) and the
  weakest is **{worst}** (R² = {m.loc[worst, 'R²']:.2f}).
- **Residuals** are centred near zero (mean residuals of {m_res[0]:+.1f}, {m_res[1]:+.1f} and {m_res[2]:+.1f} wt% for char, bio-oil
  and gas), so there is no large systematic bias. Char errors grow with the predicted char yield (RMSE of {lowT:.1f} wt% in the lowest third
  of predictions against {highT:.1f} wt% in the highest third): high-char runs are the least predictable.
        """
    )

with tab3:
    labels = [f"{INPUTS[c][0]} ({c})" for c in importance.index]
    fig = go.Figure(go.Bar(x=importance.values, y=labels, orientation="h", marker_color="#257de0",
                           hovertemplate="%{y}: +%{x:.2f} wt% RMSE when shuffled<extra></extra>"))
    fig.update_xaxes(title="Increase in test RMSE when the input is shuffled (wt%)")
    fig.update_layout(title=dict(text="Permutation importance of the 12 inputs", font=dict(size=15)), bargap=0.35)
    show(style(fig, 440))
    top = importance.sort_values(ascending=False).head(5)
    st.markdown(
        "**Interpretation.** The inputs the model relies on most are: "
        + ", ".join(f"**{INPUTS[c][0]}**" for c in top.index)
        + ".\n\n"
        "- **Temperature** is the main process lever and the only operating variable among the top inputs, consistent with the "
        "kinetics of devolatilisation and cracking: it sets how far the biomass has decomposed and how much vapour is cracked.\n"
        "- **Volatile matter and oxygen** reflect the carbohydrate / lignin make-up of the feedstock, which controls how much "
        "material can leave as vapour instead of char.\n"
        "- **Carbon and nitrogen** rank high partly because each feedstock has a characteristic C and N value, so the model can "
        "recognise feedstocks it has seen before. They should therefore not be read as pure cause-and-effect drivers."
    )

with tab4:
    st.markdown(
        """
- **Optimistic test scores.** The data were split randomly, and many runs are the same feedstock at different temperatures,
  so test runs usually have sibling runs of the same biomass in the training set. The accuracy shown applies to feedstocks that
  resemble the training feedstocks; for a completely new biomass the error will be larger.
- **Training range.** Inputs are limited to the ranges seen in the data. Extreme conditions (very high temperature,
  fast pyrolysis, high gas flows) were partly removed by the Z-score outlier filter and are poorly covered.
- **Yields are not forced to sum to 100 wt%.** Each yield is predicted separately and the raw source data do not always close the
  mass balance.
- **Mixed sources.** The data come from many laboratories and reactor types; reactor type, vapour residence time and
  feedstock lignocellulosic composition are not inputs, so part of the variation cannot be explained.
- **Not a substitute for experiments or mechanistic simulation** when designing or scaling up a reactor.
        """
    )
