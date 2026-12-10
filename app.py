"""
GROUP C: MAGALA MUHUSINU   MBUYA CHRISTINE FRIDAH
Part C, Q4: Streamlit prototype for the District Agricultural Officer.
Predicts the chance of a heavy-rain day (>= 20 mm) TOMORROW from today's conditions, using the
recommended statistical model saved by stat_model.py / ml_model.py.

Run:  python -m pip install streamlit
      streamlit run app.py
"""
import os
import pickle

import numpy as np
import pandas as pd
import streamlit as st

ACCESS = "B40820_B36111"
MODEL_FILE = f"{ACCESS}_recommended_model.pkl"
HUM_REF_DEFAULT = 7.5
RED_THRESHOLD = 0.15            # the "high alert" operating point reported in the Part B results
HIGHLAND = {"Kasese", "Mbarara", "Fort Portal", "Kabale", "Mbale"}      # above the 1,248 m median split
DISTRICTS = ["Mbale", "Soroti", "Gulu", "Arua", "Pakwach", "Fort Portal", "Kasese", "Mbarara", "Kabale", "Masaka"]
SEASONS = {"Dec-Feb": "DJF", "Mar-May (first rains)": "MAM", "Jun-Aug": "JJA", "Sep-Nov (second rains)": "SON"}
BASE_RATE = (0.029, 0.0385)     # heavy-day rate in the test and training periods


def load_model():
    if not os.path.exists(MODEL_FILE):
        return None
    with open(MODEL_FILE, "rb") as fh:
        return pickle.load(fh)


def build_x(names, inp, hum_ref):
    """Design vector in the same order as the model's coefficients."""
    hum10 = inp["humidity"] / 10 - hum_ref
    season = inp["season"]
    vals = {
        "Intercept": 1.0,
        "rain1": inp["rain_today"] / 10, "prior6": inp["rain_prior6"] / 10,
        "rain1_log": np.log1p(inp["rain_today"]), "prior6_log": np.log1p(inp["rain_prior6"]),
        "hum10": hum10, "dpres": inp["dpres"], "temp": inp["temp"], "wind": inp["wind"], "solar": inp["solar"],
        "highland": float(inp["highland"]),
    }
    for s in ["DJF", "JJA", "MAM", "SON"]:
        vals[f"season_{s}"] = float(season == s)
        vals[f"hum_{s}"] = hum10 * float(season == s)
    missing = [n for n in names if n not in vals]
    if missing:
        raise KeyError(f"Model uses terms the app does not know: {missing}")
    return np.array([vals[n] for n in names], dtype=float)


def predict(rec, inp):
    params = pd.Series(rec["params_dict"])
    x = build_x(list(params.index), inp, rec.get("hum_ref", HUM_REF_DEFAULT))
    cov = rec["cov_params"].loc[params.index, params.index].values
    eta = float(x @ params.values)
    se = float(np.sqrt(max(x @ cov @ x, 0.0)))
    f = lambda z: 1 / (1 + np.exp(-z))
    return f(eta), f(eta - 1.96 * se), f(eta + 1.96 * se)


def tier(p, amber):
    if p >= RED_THRESHOLD:
        return "red"
    if p >= amber:
        return "amber"
    return "green"


ACTIONS = {
    "red": ("HIGH ALERT: heavy rain likely tomorrow",
            ["Issue an early warning to farmers and sub-county extension staff today.",
             "Clear drainage channels and check low-lying gardens and stores.",
             "Advise harvesting or moving drying produce (maize, beans, coffee) under cover.",
             "Postpone spraying, fertiliser application and transplanting.",
             "On steep slopes, alert communities to landslide risk and keep roads and bridges under watch."]),
    "amber": ("WATCH: raised chance of heavy rain tomorrow",
              ["Put extension staff on standby and monitor the next forecast update.",
               "Advise farmers to avoid spraying and fertiliser application tomorrow.",
               "Check drainage in flood-prone gardens and cover harvested produce."]),
    "green": ("ROUTINE: heavy rain is not expected",
              ["No special action. Continue normal advisories.",
               "Remember that this does not rule out heavy rain: the model misses roughly 45% of heavy-rain days."]),
}
SEASON_NOTES = {
    "SON": "Sep-Nov is the peak-risk season: heavy-rain days are about 1.3 times more frequent than in Mar-May.",
    "MAM": "Mar-May is the first rainy season. Heavy-rain days are somewhat less frequent than in Sep-Nov.",
    "JJA": "Jun-Aug is not completely safe: about 3.5% of days still bring 20 mm or more.",
    "DJF": "Dec-Feb is the driest period, with heavy-rain days the least frequent of the year.",
}


def main():
    st.set_page_config(page_title="Heavy-rain early warning", page_icon="🌧️", layout="wide")
    st.title("🌧️ Heavy-rain early warning for district agricultural officers")
    st.caption("Predicts the chance of a day with 20 mm or more of rain TOMORROW, from today's conditions.")

    rec = load_model()
    if rec is None:
        st.error(f"Model file {MODEL_FILE} not found. Put it in the same folder as app.py.")
        return
    if rec.get("type") != "stat" or "params_dict" not in rec:
        st.error("This app expects the statistical model package (type 'stat'). Rerun stat_model.py and ml_model.py.")
        return
    amber = float(rec["threshold"])

    with st.sidebar:
        st.header("Today's conditions")
        district = st.selectbox("District", DISTRICTS)
        season_label = st.selectbox("Season of TOMORROW", list(SEASONS), index=3)
        rain_today = st.slider("Rain today (mm)", 0.0, 150.0, 0.0, 0.5)
        rain_prior = st.slider("Rain over the previous 6 days (mm)", 0.0, 300.0, 20.0, 1.0)
        humidity = st.slider("Humidity today (%)", 30, 100, 75)
        dpres = st.slider("Pressure change since yesterday (hPa)", -5.0, 5.0, 0.0, 0.1,
                          help="Negative means pressure is falling, which raises the chance of heavy rain.")
        temp = st.slider("Temperature today (C)", 12.0, 34.0, 22.0, 0.5)
        wind = st.slider("Wind speed today (m/s)", 0.0, 6.0, 1.5, 0.1)
        solar = st.slider("Solar radiation today (MJ/m2/day)", 5.0, 30.0, 19.0, 0.5)
        st.caption("The model was trained on gridded NASA POWER data, so use satellite-grid or "
                   "forecast-service values where you can, not a single gauge.")

    inp = {"rain_today": rain_today, "rain_prior6": rain_prior, "humidity": humidity, "dpres": dpres,
           "temp": temp, "wind": wind, "solar": solar, "season": SEASONS[season_label],
           "highland": district in HIGHLAND}
    p, lo, hi = predict(rec, inp)
    t = tier(p, amber)
    headline, actions = ACTIONS[t]
    avg = np.mean(BASE_RATE)

    c1, c2, c3 = st.columns(3)
    c1.metric("Chance of heavy rain tomorrow", f"{p:.1%}", help="Probability of 20 mm or more at this location.")
    c2.metric("Plausible range (95%)", f"{lo:.1%} to {hi:.1%}")
    c3.metric("Compared with an average day", f"{p / avg:.1f}x", help=f"An average day has about {avg:.1%} chance.")

    st.subheader("Recommendation")
    box = {"red": st.error, "amber": st.warning, "green": st.success}[t]
    box(f"**{headline}** (district: {district})")
    for a in actions:
        st.markdown(f"- {a}")
    st.info(SEASON_NOTES[inp["season"]])

    st.progress(min(p / 0.3, 1.0), text=f"Risk level (bar is full at 30%). Amber from {amber:.1%}, red from {RED_THRESHOLD:.0%}.")

    with st.expander("How reliable is this? (read before relying on it)"):
        st.markdown(
            f"- Tested on 15 months of unseen data (4,590 district-days), the model ranks risky days well "
            f"(ROC-AUC about 0.82, against 0.61 for 'use the season' and 0.58 for 'it rained today').\n"
            f"- At the amber level it catches about 55% of heavy-rain days, but about 7 in 8 amber alerts are false alarms.\n"
            f"- Red alerts ({RED_THRESHOLD:.0%} and above) are right about 1 time in 5 and catch about a quarter of events.\n"
            f"- Green does **not** mean safe: roughly 45% of heavy-rain days arrive without an amber or red alert.\n"
            f"- Rainfall is a gridded estimate, not a gauge reading. Local storms and river floods driven by "
            f"upstream rain are not captured.")
    with st.expander("Monitoring plan"):
        st.markdown(
            "- **Monthly:** compare predicted and observed heavy-rain days per district; record red and amber alerts and what happened.\n"
            "- **Quarterly:** recompute PR-AUC and the calibration slope on new data. Retrain if the slope leaves 0.8 to 1.2 "
            "or PR-AUC falls to the 'it rained today' level (about 0.06).\n"
            "- **Annually:** retrain after the Sep-Nov season, and check that input distributions have not shifted.\n"
            "- **Always:** tell the model owner if the rainfall data source or grid changes.")
    with st.expander("Model details"):
        params = pd.Series(rec["params_dict"])
        st.dataframe(pd.DataFrame({"coefficient (log-odds)": params.round(4), "odds ratio": np.exp(params).round(3)}))


if __name__ == "__main__":
    main()
