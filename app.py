from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

HERE = Path(__file__).parent
st.set_page_config(page_title="Biomass Pyrolysis Yield Predictor", layout="wide")

NAMES = {"Solid phase": "Solid (char)", "Liquid phase": "Liquid (bio-oil)", "Gas phase": "Gas"}
COLORS = {"Solid phase": "#6b4f3a", "Liquid phase": "#d98324", "Gas phase": "#3a7ca5"}
# label, unit, step
INPUTS = {
    "M": ("Moisture", "wt%", 0.1), "Ash": ("Ash", "wt%", 0.1), "VM": ("Volatile matter", "wt%", 0.1), "FC": ("Fixed carbon", "wt%", 0.1),
    "C": ("Carbon", "wt%", 0.1), "H": ("Hydrogen", "wt%", 0.1), "O": ("Oxygen", "wt%", 0.1), "N": ("Nitrogen", "wt%", 0.05),
    "PS": ("Particle size", "mm", 0.05), "FT": ("Final pyrolysis temperature", "°C", 10.0),
    "HR": ("Heating rate", "°C/min", 5.0), "FR": ("Carrier gas flow rate", "mL/min", 10.0),
}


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

# ------------------------------------------------------------------ sidebar inputs
st.sidebar.header("Process inputs")
st.sidebar.caption("Slider limits are the ranges seen in the training data.")
values = {}
groups = [("Proximate analysis (as-received biomass)", ["M", "Ash", "VM", "FC"]),
          ("Ultimate analysis", ["C", "H", "O", "N"]),
          ("Operating conditions", ["PS", "FT", "HR", "FR"])]
for title, cols in groups:
    st.sidebar.subheader(title)
    for c in cols:
        label, unit, step = INPUTS[c]
        values[c] = st.sidebar.slider(f"{label} ({unit})", float(lo[c]), float(hi[c]), float(med[c]), step=step, key=c)

x = pd.DataFrame([values])[FEATURES]
prox, ult = x[["M", "Ash", "VM", "FC"]].sum(axis=1).iloc[0], x[["C", "H", "O", "N"]].sum(axis=1).iloc[0]

# ------------------------------------------------------------------ 1. introduction
st.title("Biomass Pyrolysis Yield Predictor")
st.caption("Machine-learning model for the product distribution of biomass pyrolysis")

st.header("1. About this tool")
c1, c2 = st.columns([3, 2])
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
    st.markdown("**Model summary**")
    st.table(pd.DataFrame({
        "": ["Algorithm", "Outputs", "Inputs", "Training runs", "Test runs"],
        "Value": ["Random Forest (500 trees, tuned)", "Solid, liquid, gas yield (wt%)", "12 (analysis + conditions)",
                  str(len(train)), str(len(test))],
    }).set_index(""))
    st.caption("Data: 751-run biomass pyrolysis dataset (Kaggle: mustafakeser4/biomass-pyrolysis-data), "
               "cleaned with duplicate removal, Z-score outlier removal and mean imputation.")

# ------------------------------------------------------------------ 2/3. prediction
st.header("2. Live model prediction")
pred = model.predict(x)[0]
cols = st.columns(4)
for col, t, v in zip(cols[:3], TARGETS, pred):
    col.metric(NAMES[t], f"{v:.1f} wt%")
cols[3].metric("Sum of predicted yields", f"{pred.sum():.1f} wt%",
               help="The model predicts each yield separately, so the sum is not forced to 100 %.")

left, right = st.columns([2, 3])
with left:
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.bar([NAMES[t] for t in TARGETS], pred, color=[COLORS[t] for t in TARGETS])
    for i, v in enumerate(pred):
        ax.text(i, v + 0.5, f"{v:.1f}", ha="center")
    ax.set_ylabel("Yield (wt%)"); ax.set_ylim(0, max(60, pred.max() + 8)); ax.grid(axis="y", alpha=0.3)
    st.pyplot(fig, clear_figure=True)
with right:
    st.markdown("**Input checks**")
    st.write(f"Proximate analysis sum (M + Ash + VM + FC): **{prox:.1f} wt%**")
    st.write(f"Ultimate analysis sum (C + H + O + N): **{ult:.1f} wt%**")
    if abs(prox - 100) > 5:
        st.warning("The proximate analysis does not add up to about 100 wt%. Check the feedstock data; the prediction is "
                   "still computed from the values entered.")
    if abs(ult - 100) > 5:
        st.warning("The ultimate analysis (C + H + O + N) does not add up to about 100 wt%. Check the feedstock data.")
    if abs(prox - 100) <= 5 and abs(ult - 100) <= 5:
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
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, t in enumerate(TARGETS):
        ax.plot(grid, sp[:, i], lw=2.2, color=COLORS[t], label=NAMES[t])
    ax.axvline(values[var], color="grey", ls="--", lw=1, label="current value")
    ax.set_xlabel(f"{INPUTS[var][0]} ({INPUTS[var][1]})"); ax.set_ylabel("Predicted yield (wt%)")
    ax.grid(alpha=0.3); ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15), frameon=False)
    st.pyplot(fig, clear_figure=True)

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
    fig, ax = plt.subplots(2, 3, figsize=(12, 7))
    for i, t in enumerate(TARGETS):
        yt, yp = test[t].values, test_pred[:, i]
        r = metrics.iloc[i]["RMSE (wt%)"]
        l, h = min(yt.min(), yp.min()) - 2, max(yt.max(), yp.max()) + 2
        ax[0, i].plot([l, h], [l, h], "k--", lw=1)
        ax[0, i].fill_between([l, h], [l - r, h - r], [l + r, h + r], color=COLORS[t], alpha=0.12, label="±RMSE")
        ax[0, i].scatter(yt, yp, s=16, alpha=0.7, color=COLORS[t])
        ax[0, i].set_title(f"{NAMES[t]}: R² = {metrics.iloc[i]['R²']:.2f}")
        ax[0, i].set_xlabel("Measured (wt%)"); ax[0, i].set_ylabel("Predicted (wt%)"); ax[0, i].set_xlim(l, h); ax[0, i].set_ylim(l, h)
        ax[1, i].scatter(yp, yt - yp, s=16, alpha=0.7, color=COLORS[t]); ax[1, i].axhline(0, color="k", lw=1)
        ax[1, i].set_title(f"{NAMES[t]}: residuals"); ax[1, i].set_xlabel("Predicted (wt%)"); ax[1, i].set_ylabel("Measured − predicted (wt%)")
    ax[0, 0].legend(loc="upper left"); fig.suptitle("Parity plots (top) and residual plots (bottom), test set"); fig.tight_layout()
    st.pyplot(fig, clear_figure=True)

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
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = [f"{INPUTS[c][0]} ({c})" for c in importance.index]
    ax.barh(labels, importance.values, color="teal")
    ax.set_xlabel("Increase in test RMSE when the input is shuffled (wt%)"); ax.grid(axis="x", alpha=0.3)
    st.pyplot(fig, clear_figure=True)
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
