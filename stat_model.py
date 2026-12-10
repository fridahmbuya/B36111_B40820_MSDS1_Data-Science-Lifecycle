"""
GROUP C   MAGALA MUHUSINU       MBUYA CHRISTINE FRIDAY
Part B, Milestone 2: Statistical modelling
Input : {ACCESS}_clean.csv
Output: printed results, figures/, {ACCESS}_Stat_model.pkl, split_info.json,
        test_predictions.csv (reused by the ML script so all models share one test set),
        sensitivity_table.csv

Run:  python -m pip install statsmodels scikit-learn
      python stat_model.py > stat_log.txt
"""
import os
import json
import pickle
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss, log_loss,
                             f1_score, precision_score, recall_score, confusion_matrix,
                             roc_curve, precision_recall_curve)
from sklearn.model_selection import GroupKFold
from scipy import stats

warnings.filterwarnings("ignore")
ACCESS = "B40820_B36111"
SEED = 42
rng = np.random.default_rng(SEED)
os.makedirs("figures", exist_ok=True)
DAY = pd.Timedelta(days=1)


def title(s):
    print("\n" + "=" * 78 + f"\n{s}\n" + "=" * 78)


def save_fig(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png", dpi=150)
    plt.close()


#  Data
df = pd.read_csv(f"{ACCESS}_clean.csv", parse_dates=["date"])
df = df.sort_values(["date", "district"]).reset_index(drop=True)
df["target_date"] = df["date"] + DAY

# Fixed unit rescaling (constants, not fitted on data, so no leakage)
df["rain1"] = df["rain_lag1"] / 10                                        # today, per 10 mm
df["prior6"] = (df["rain_roll7"] - df["rain_lag1"]).clip(lower=0) / 10    # previous 6 days, per 10 mm
HUM_REF = 7.5                                                              # 75% humidity, fixed constant
df["hum10"] = df["humidity_lag1"] / 10 - HUM_REF                          # per 10 points, centred at 75%
df["dpres"] = df["pressure_change"] * 10                                  # kPa to hPa
df["rain1_era5"] = df["rain_era5_lag1"] / 10
df["prior6_era5"] = (df["rain_era5_roll7"] - df["rain_era5_lag1"]).clip(lower=0) / 10
df["rain1_cap"] = df["rain_lag1"].clip(upper=100) / 10
df["rain1_log"] = np.log1p(df["rain_lag1"])
df["prior6_log"] = np.log1p((df["rain_roll7"] - df["rain_lag1"]).clip(lower=0))
df["rain1_era5_log"] = np.log1p(df["rain_era5_lag1"])
df["prior6_era5_log"] = np.log1p((df["rain_era5_roll7"] - df["rain_era5_lag1"]).clip(lower=0))
df["rain1_cap_log"] = np.log1p(df["rain_lag1"].clip(upper=100))
df["heavy10_next"] = (df["rain_next"] >= 10).astype(int)
for s in ["DJF", "JJA", "MAM", "SON"]:
    df[f"season_{s}"] = (df["season_next"] == s).astype(int)
    df[f"hum_{s}"] = df["hum10"] * df[f"season_{s}"]
df["week"] = pd.factorize(df["date"].dt.to_period("W").astype(str))[0]

#  Time-based split
dates = np.sort(df["date"].unique())
cut = pd.Timestamp(dates[int(len(dates) * 0.82)])           # first test day
train_all = df[df["date"] <= cut - 2 * DAY].copy()          # one-day gap: row at cut-1 is dropped
test = df[df["date"] >= cut].copy()
tdates = np.sort(train_all["date"].unique())
vcut = pd.Timestamp(tdates[int(len(tdates) * 0.82)])
fit_part = train_all[train_all["date"] <= vcut - 2 * DAY].copy()
val_part = train_all[train_all["date"] >= vcut].copy()


def build_formula(target="heavy_next", r1=None, p6=None, interaction=False, drop=()):
    r1, p6 = r1 or R1, p6 or P6
    hum = "hum_DJF + hum_JJA + hum_MAM + hum_SON" if interaction else "hum10"
    terms = [r1, p6, hum, "dpres", "temp", "wind", "solar",
             "season_JJA", "season_MAM", "season_SON", "highland"]
    terms = [t for t in terms if t not in drop]
    return f"{target} ~ " + " + ".join(terms)


def fit_glm(data, formula, robust=True):
    m = smf.glm(formula, data=data, family=sm.families.Binomial())
    if robust:
        return m.fit(cov_type="cluster", cov_kwds={"groups": data["week"].values})
    return m.fit()


def metrics(y, p, thr=None):
    out = {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
           "brier": brier_score_loss(y, p), "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))}
    if thr is not None:
        yh = (np.asarray(p) >= thr).astype(int)
        out.update(threshold=thr, precision=precision_score(y, yh, zero_division=0),
                   recall=recall_score(y, yh), f1=f1_score(y, yh))
    return out


def best_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[int(np.nanargmax(f1[:-1]))])


def threshold_for_recall(y, p, target=0.5):
    """Largest threshold that still catches at least `target` of the events (chosen on validation data only)."""
    prec, rec, thr = precision_recall_curve(y, p)
    ok = np.where(rec[:-1] >= target)[0]
    return float(thr[ok[-1]]) if len(ok) else best_threshold(y, p)


def ic(res):
    k, n = len(res.params), int(res.nobs)
    return -2 * res.llf + 2 * k, -2 * res.llf + k * np.log(n)


title("Functional form decision for rainfall (training data only)")
_core = "hum10 + dpres + temp + wind + solar + season_JJA + season_MAM + season_SON + highland"
_lin = fit_glm(train_all, f"heavy_next ~ rain1 + prior6 + {_core}", robust=False)
_log = fit_glm(train_all, f"heavy_next ~ rain1_log + prior6_log + {_core}", robust=False)
aic_lin, aic_log = ic(_lin)[0], ic(_log)[0]
print(f"Training AIC: linear rain = {aic_lin:.1f}, log(1 + rain) = {aic_log:.1f}")
USE_LOG = bool(aic_log < aic_lin)
R1, P6 = ("rain1_log", "prior6_log") if USE_LOG else ("rain1", "prior6")
print("Rainfall enters the model as", "log(1 + mm)" if USE_LOG else "linear mm",
      "(chosen on training AIC, not on test results)")

# Model specification
title("SPLIT SUMMARY")
for name, d in [("train (all)", train_all), ("  fit part", fit_part), ("  validation", val_part), ("test", test)]:
    print(f"{name:12s} rows={len(d):6d}  dates {d['date'].min().date()} to {d['date'].max().date()}  "
          f"heavy rate={d['heavy_next'].mean():.2%}")

title("Q1a. Model family justification (evidence)")
print("Outcome: binary heavy-rain day tomorrow (>= 20 mm). Class balance (train):")
print(train_all["heavy_next"].value_counts().sort_index().to_string())
print(f"Imbalance ratio {(train_all['heavy_next'] == 0).sum() / (train_all['heavy_next'] == 1).sum():.1f}:1")
print("Count version (EDA): variance/mean = 1.84, so overdispersed. Daily binary outcome is used instead of counts.")

title("Baselines (fit on training data only)")
y_fit, y_val, y_test = fit_part["heavy_next"], val_part["heavy_next"], test["heavy_next"]
prior_rate = train_all["heavy_next"].mean()
clim_all = train_all.groupby("season_next")["heavy_next"].mean()
clim_fit = fit_part.groupby("season_next")["heavy_next"].mean()
p_prior_test = np.full(len(test), prior_rate)
p_clim_test = test["season_next"].map(clim_all).values
p_persist_test = (test["rain_lag1"] >= 20).astype(float).values
thr_clim = threshold_for_recall(y_val, val_part["season_next"].map(clim_fit).values)
thr_persist = 0.5
rows = [
    {"model": "Baseline 1: constant (training rate)", **metrics(y_test, p_prior_test)},
    {"model": "Baseline 2: seasonal climatology", **metrics(y_test, p_clim_test, thr_clim)},
    {"model": "Baseline 3: persistence (heavy today)", **metrics(y_test, p_persist_test, thr_persist)},
]
base_table = pd.DataFrame(rows)
print(base_table.round(4).to_string(index=False))

title("Q1b. Interaction: humidity x season (does it improve fit?)")
f_base = build_formula(interaction=False)
f_int = build_formula(interaction=True)
res_base = fit_glm(train_all, f_base)
res_int = fit_glm(train_all, f_int)
res_base_plain = fit_glm(train_all, f_base, robust=False)
res_int_plain = fit_glm(train_all, f_int, robust=False)


def ic(res):
    k, n = len(res.params), int(res.nobs)
    return -2 * res.llf + 2 * k, -2 * res.llf + k * np.log(n)


aic_b, bic_b = ic(res_base_plain)
aic_i, bic_i = ic(res_int_plain)
lr = 2 * (res_int_plain.llf - res_base_plain.llf)
p_lr = stats.chi2.sf(lr, 3)
print(pd.DataFrame({"model": ["without interaction", "with humidity x season"],
                    "log-lik": [res_base_plain.llf, res_int_plain.llf],
                    "AIC": [aic_b, aic_i], "BIC": [bic_b, bic_i]}).round(2).to_string(index=False))
print(f"Likelihood-ratio test (3 df): chi2 = {lr:.2f}, p = {p_lr:.4g}")
USE_INT = bool(p_lr < 0.05 and aic_i < aic_b)
print("Decision:", "KEEP interaction (LR p < 0.05 and lower AIC)" if USE_INT
      else "DROP interaction (no clear improvement); final model has no interaction")
f_final = f_int if USE_INT else f_base
res_final = res_int if USE_INT else res_base

print("\nHumidity odds ratio per +10 points, by season (from the interaction model, robust CI):")
ci_i = np.exp(res_int.conf_int())
for s in ["DJF", "JJA", "MAM", "SON"]:
    nme = f"hum_{s}"
    print(f"  {s}: OR = {np.exp(res_int.params[nme]):.3f}  95% CI [{ci_i.loc[nme, 0]:.3f}, {ci_i.loc[nme, 1]:.3f}]")

title("Q1c. Final model coefficients as odds ratios (cluster-robust by calendar week)")
units = {"rain1": "per +10 mm of rain today", "prior6": "per +10 mm in the previous 6 days",
         "hum10": "per +10 points humidity", "dpres": "per +1 hPa pressure change",
         "temp": "per +1 C", "wind": "per +1 m/s", "solar": "per +1 MJ/m2/day",
         "season_JJA": "Jun-Aug vs Dec-Feb", "season_MAM": "Mar-May vs Dec-Feb",
         "season_SON": "Sep-Nov vs Dec-Feb", "highland": "highland vs lowland",
         "rain1_log": "per 1 log-unit of (1 + rain today, mm)", "prior6_log": "per 1 log-unit of (1 + rain, previous 6 days, mm)",
         "hum_DJF": "humidity slope in Dec-Feb", "hum_JJA": "humidity slope in Jun-Aug",
         "hum_MAM": "humidity slope in Mar-May", "hum_SON": "humidity slope in Sep-Nov"}
ci = np.exp(res_final.conf_int())
tab = pd.DataFrame({"meaning": [units.get(k, k) for k in res_final.params.index],
                    "OR": np.exp(res_final.params), "CI_low": ci[0], "CI_high": ci[1],
                    "p_robust": res_final.pvalues,
                    "p_model_based": (res_int_plain if USE_INT else res_base_plain).pvalues})
for c_ in ["OR_per_doubling", "dbl_low", "dbl_high"]:
    tab[c_] = np.nan
for nme in [n_ for n_ in tab.index if n_.endswith("_log")]:
    b_, lo_, hi_ = res_final.params[nme], np.log(tab.loc[nme, "CI_low"]), np.log(tab.loc[nme, "CI_high"])
    tab.loc[nme, ["OR_per_doubling", "dbl_low", "dbl_high"]] = np.exp(np.array([b_, lo_, hi_]) * np.log(2))
print(tab.drop(index="Intercept").round(4).to_string())
if USE_LOG:
    print("Log terms: OR_per_doubling is the odds ratio when (1 + rain in mm) doubles, e.g. 4 mm to 9 mm.")
print("Season coefficients are evaluated at 75% humidity (humidity is centred at a fixed 75%).")
print("Odds ratio > 1 raises the odds of a heavy-rain day tomorrow; < 1 lowers them.")

title("Q1d. Compare regression with the Part A hypothesis tests (no-interaction model)")
cb = np.exp(res_base.conf_int())
for nme, lab in [("highland", "H2 highland vs lowland (adjusted)"), ("season_MAM", "Mar-May vs Dec-Feb"),
                 ("season_JJA", "Jun-Aug vs Dec-Feb"), ("season_SON", "Sep-Nov vs Dec-Feb")]:
    print(f"  {lab}: OR = {np.exp(res_base.params[nme]):.3f}  CI [{cb.loc[nme, 0]:.3f}, {cb.loc[nme, 1]:.3f}]  "
          f"p = {res_base.pvalues[nme]:.4f}")
t_con = res_base.t_test("season_SON - season_MAM = 0")
est = float(np.squeeze(t_con.effect))
sd = float(np.squeeze(t_con.sd))
print(f"  H3 Sep-Nov vs Mar-May (adjusted): OR = {np.exp(est):.3f}  CI [{np.exp(est - 1.96 * sd):.3f}, "
      f"{np.exp(est + 1.96 * sd):.3f}]  p = {float(np.squeeze(t_con.pvalue)):.4f}")

# Diagnostics
title("Q2a/b. Goodness of fit, calibration, functional form (final model, training data)")
p_tr = res_final.predict(train_all)

def hosmer_lemeshow_fn(y, p, g=10):
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["bin"] = pd.qcut(d["p"], g, duplicates="drop")
    t = d.groupby("bin", observed=True).agg(n=("y", "size"), obs=("y", "sum"), exp=("p", "sum"))
    stat = (((t["obs"] - t["exp"]) ** 2) / (t["exp"] * (1 - t["exp"] / t["n"]))).sum()
    return stat, stats.chi2.sf(stat, max(len(t) - 2, 1)), t


hl, hl_p, hl_tab = hosmer_lemeshow_fn(train_all["heavy_next"], p_tr)
print(f"Deviance / df = {res_final.deviance / res_final.df_resid:.3f}   "
      f"Pearson chi2 / df = {res_final.pearson_chi2 / res_final.df_resid:.3f}")
print("Note: for binary outcomes deviance/df and Pearson/df are not reliable fit measures, so rely on "
      "Hosmer-Lemeshow and calibration below.")
print(f"Hosmer-Lemeshow (train, 10 groups): chi2 = {hl:.2f}, p = {hl_p:.4g}")
print(hl_tab.round(1).to_string())

p_te_final = res_final.predict(test)
lp = np.log(np.clip(p_te_final, 1e-6, 1 - 1e-6) / (1 - np.clip(p_te_final, 1e-6, 1 - 1e-6)))
cal = sm.Logit(y_test.values, sm.add_constant(lp.values)).fit(disp=0)
print(f"Calibration on test: intercept = {cal.params[0]:.3f} (ideal 0), slope = {cal.params[1]:.3f} (ideal 1)")

hl_te, hl_te_p, hl_te_tab = hosmer_lemeshow_fn(y_test, p_te_final)
plt.figure(figsize=(5, 5))
plt.plot(hl_te_tab["exp"] / hl_te_tab["n"], hl_te_tab["obs"] / hl_te_tab["n"], "o-", label="model")
mx = max((hl_te_tab["exp"] / hl_te_tab["n"]).max(), (hl_te_tab["obs"] / hl_te_tab["n"]).max())
plt.plot([0, mx], [0, mx], "k--", label="perfect")
plt.xlabel("Mean predicted probability")
plt.ylabel("Observed heavy-day rate")
plt.title("Calibration on the test set (deciles)")
plt.legend()
save_fig("fig7_calibration")

sq = [R1, P6, "hum10", "dpres", "temp", "wind", "solar"]
f_sq = f_base + " + " + " + ".join(f"I({v}**2)" for v in sq)
res_sq = fit_glm(train_all, f_sq, robust=False)
lr_sq = 2 * (res_sq.llf - res_base_plain.llf)
sqn = [n for n in res_sq.params.index if n.startswith("I(")]
print("Squared-term p-values (model-based):", res_sq.pvalues[sqn].round(4).to_dict())
print(f"Functional form (adds squared terms, 7 df): chi2 = {lr_sq:.2f}, p = {stats.chi2.sf(lr_sq, 7):.4g}")

fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, v in zip(ax, [R1, P6, "hum10"]):
    b = pd.qcut(train_all[v], 10, duplicates="drop")
    g = train_all.groupby(b, observed=True).agg(x=(v, "mean"), y=("heavy_next", "mean"))
    yy = g["y"].clip(1e-4, 1 - 1e-4)
    a.plot(g["x"], np.log(yy / (1 - yy)), "o-")
    a.set_title(f"Empirical log-odds vs {v}")
    a.set_xlabel(v)
save_fig("fig8_linearity_log_odds")

title("Q2c. Multicollinearity (VIF, main-effects model)")
X = pd.DataFrame(res_base_plain.model.exog, columns=res_base_plain.model.exog_names)
vif = pd.Series([variance_inflation_factor(X.values, i) for i in range(X.shape[1])], index=X.columns)
print(vif.drop("Intercept").round(2).to_string())
print("Rule of thumb: VIF > 5 is a concern, > 10 is serious. Season dummies are naturally linked.")

title("Q2d. Independence of observations")
tr = train_all.copy()
tr["pearson"] = res_final.resid_pearson
ac = []
for d_, g_ in tr.sort_values("date").groupby("district"):
    ac.append(g_["pearson"].autocorr(1))
print(f"Lag-1 autocorrelation of Pearson residuals within district: mean = {np.mean(ac):.3f} "
      f"(range {min(ac):.3f} to {max(ac):.3f})")
wide = tr.pivot(index="date", columns="district", values="pearson")
cm = wide.corr().values
print(f"Mean pairwise residual correlation across districts on the same day: {cm[np.triu_indices_from(cm, 1)].mean():.3f}")
dm = wide.mean(axis=1)
lb = acorr_ljungbox(dm, lags=[7, 14], return_df=True)
print("Ljung-Box on the daily mean residual:\n", lb.round(4).to_string())
plot_acf(dm, lags=30)
plt.title("ACF of daily mean Pearson residuals")
save_fig("fig10_residual_acf")
print("Strategy: observations are dependent in time and across districts, so SEs are clustered by calendar week "
      "and validation is time-based with a gap, plus GroupKFold by district as a robustness check.")

title(" Influential observations (Cook's distance, training data)")
try:
    infl = res_final.get_influence()
    cd = infl.cooks_distance
    cd = cd[0] if isinstance(cd, tuple) else cd
    cd = np.asarray(cd)
    print(f"Max Cook's D = {cd.max():.4f}; rows above 4/n: {(cd > 4 / len(cd)).sum()} ({(cd > 4 / len(cd)).mean():.2%})")
    top = train_all.assign(cooks=cd).nlargest(5, "cooks")[["district", "date", "rain_lag1", "heavy_next", "cooks"]]
    print(top.round(4).to_string(index=False))
except Exception as e:
    print("Influence diagnostics unavailable:", e)

# Leakage and Validation
title("Q3. Leakage assessment and validation design")
key = lambda d: set(zip(d["district"], d["date"]))
print("Train/test overlap of district-days:", len(key(train_all) & key(test)))
print(f"Last training row date: {train_all['date'].max().date()} (its target day is {(train_all['date'].max() + DAY).date()})")
print(f"First test row date:    {test['date'].min().date()}")
print("One-day gap dropped:", (cut - DAY).date(), "(its target day is the first test feature day)")
print("Scaling: features are rescaled by fixed constants only, nothing is fitted before the split.")
print("Predictors use information up to day t only; target is day t+1; humidity and pressure are lagged.")

gkf = GroupKFold(n_splits=5)
g_rows = []
for k, (a, b) in enumerate(gkf.split(train_all, groups=train_all["district"])):
    trn, val = train_all.iloc[a], train_all.iloc[b]
    r = fit_glm(trn, f_final, robust=False)
    pv = r.predict(val)
    g_rows.append({"fold": k + 1, "held_out": ", ".join(sorted(val["district"].unique())),
                   "roc_auc": roc_auc_score(val["heavy_next"], pv), "pr_auc": average_precision_score(val["heavy_next"], pv)})
print("\nGroupKFold by district (spatial transfer; sites share weather, so this is not full independence):")
print(pd.DataFrame(g_rows).round(3).to_string(index=False))

t_rows = []
cuts = [int(len(tdates) * f) for f in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]]
for k in range(5):
    v0, v1 = pd.Timestamp(tdates[cuts[k]]), cuts[k + 1]
    v_end = pd.Timestamp(tdates[min(v1, len(tdates)) - 1])
    trn = train_all[train_all["date"] <= v0 - 2 * DAY]
    val = train_all[(train_all["date"] >= v0) & (train_all["date"] <= v_end)]
    r = fit_glm(trn, f_final, robust=False)
    pv = r.predict(val)
    t_rows.append({"fold": k + 1, "val_from": v0.date(), "val_to": v_end.date(),
                   "roc_auc": roc_auc_score(val["heavy_next"], pv), "pr_auc": average_precision_score(val["heavy_next"], pv)})
print("\nExpanding-window time-based CV (training data only):")
print(pd.DataFrame(t_rows).round(3).to_string(index=False))
print("Random splitting is inappropriate: neighbouring days and districts are correlated, so random folds put "
      "near-copies of test rows in training and overstate skill (see the sensitivity table).")

# Threshold (validation only)
r_fit = fit_glm(fit_part, f_final, robust=False)
thr = threshold_for_recall(y_val, r_fit.predict(val_part))

# Sensitivity and uncertainty
title(" Sensitivity analysis (one change at a time, test-set results)")


def eval_spec(name, formula, target, rain_term, data_tr, data_te):
    r = fit_glm(data_tr, formula, robust=True)
    p = r.predict(data_te)
    yv = data_te[target]
    m = metrics(yv, p)
    ci_ = np.exp(r.conf_int().loc[rain_term]) if rain_term in r.params.index else [np.nan, np.nan]
    return {"change": name, "test_prevalence": yv.mean(), "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"],
            "pr_lift": m["pr_auc"] / yv.mean(), "brier": m["brier"],
            "OR_rain_today_per10mm": np.exp(r.params.get(rain_term, np.nan)), "OR_low": ci_[0], "OR_high": ci_[1]}


E1 = "rain1_era5_log" if USE_LOG else "rain1_era5"
E6 = "prior6_era5_log" if USE_LOG else "prior6_era5"
C1 = "rain1_cap_log" if USE_LOG else "rain1_cap"
si = []
si.append(eval_spec("Base model", f_final, "heavy_next", R1, train_all, test))
si.append(eval_spec("Rainfall source: ERA5 (target and rain features)",
                    build_formula("heavy_next_era5", E1, E6, USE_INT), "heavy_next_era5", E1, train_all, test))
si.append(eval_spec("Cap rain today at 100 mm (extremes)",
                    build_formula("heavy_next", C1, P6, USE_INT), "heavy_next", C1, train_all, test))
if USE_LOG:
    si.append(eval_spec("Linear rain instead of log(1 + rain) (functional form)",
                        build_formula("heavy_next", "rain1", "prior6", USE_INT), "heavy_next", "rain1", train_all, test))
else:
    si.append(eval_spec("log(1 + rain) instead of linear rain (functional form)",
                        build_formula("heavy_next", "rain1_log", "prior6_log", USE_INT), "heavy_next", "rain1_log", train_all, test))
si.append(eval_spec("Heavy-day threshold 10 mm instead of 20 mm",
                    build_formula("heavy10_next", interaction=USE_INT), "heavy10_next", R1, train_all, test))
si.append(eval_spec("Drop pressure change", build_formula("heavy_next", interaction=USE_INT, drop=("dpres",)),
                    "heavy_next", R1, train_all, test))
si.append(eval_spec("Drop highland flag", build_formula("heavy_next", interaction=USE_INT, drop=("highland",)),
                    "heavy_next", R1, train_all, test))
si.append(eval_spec("Toggle humidity x season interaction", build_formula("heavy_next", interaction=not USE_INT),
                    "heavy_next", R1, train_all, test))
idx = rng.permutation(len(df))
te_r, tr_r = df.iloc[idx[:len(test)]], df.iloc[idx[len(test):]]
si.append(eval_spec("Random split instead of time-based (leakage check)", f_final, "heavy_next", R1, tr_r, te_r))
sens = pd.DataFrame(si)
base_auc = sens.loc[0, "roc_auc"]
sens["conclusion_holds"] = np.where((sens["OR_low"] > 1) & ((sens["roc_auc"] - base_auc).abs() <= 0.03), "yes", "check")
print(sens.round(3).to_string(index=False))
sens.round(4).to_csv("sensitivity_table.csv", index=False)
print("OR_rain_today is per +10 mm (linear) or per log-unit (log), so compare direction and CI, not size, across rows.")
print("'yes' = rain-today odds ratio stays above 1 with its CI above 1, and test ROC-AUC within 0.03 of base.")
print("PR-AUC is not comparable across targets with different prevalence; compare pr_lift (PR-AUC / prevalence).")

title(" Uncertainty")
print("Odds-ratio confidence intervals: see Q1c (95%, cluster-robust by calendar week).")
print("Prediction intervals are not meaningful for a binary outcome; confidence intervals for the predicted "
      "probability are given for example scenarios instead.")


def scenario(rain_today, rain_prior6, humidity, season, temp=22.0, wind=1.5, solar=19.0, dpres=0.0, highland=0):
    row = {"rain1": rain_today / 10, "prior6": rain_prior6 / 10, "rain1_log": np.log1p(rain_today),
           "prior6_log": np.log1p(rain_prior6), "hum10": humidity / 10 - HUM_REF, "dpres": dpres,
           "temp": temp, "wind": wind, "solar": solar, "highland": highland}
    for s in ["DJF", "JJA", "MAM", "SON"]:
        row[f"season_{s}"] = int(season == s)
        row[f"hum_{s}"] = row["hum10"] * int(season == s)
    return row


scen = pd.DataFrame([scenario(0, 5, 65, "SON"), scenario(0, 30, 75, "SON"), scenario(25, 80, 85, "SON"),
                     scenario(25, 80, 85, "DJF")])
scen.index = ["Dry spell, SON", "Moderate, SON", "Wet spell + humid, SON", "Wet spell + humid, DJF"]
try:
    pf = res_final.get_prediction(scen).summary_frame(alpha=0.05)
    print(pf[["mean", "mean_ci_lower", "mean_ci_upper"]].round(4).to_string())
except Exception as e:
    print("Scenario intervals unavailable:", e)

pt = p_te_final.values
yt = y_test.values
wk = test["week"].values
groups = [np.where(wk == w)[0] for w in np.unique(wk)]
boots = []
for _ in range(500):
    pick = rng.integers(0, len(groups), len(groups))
    ii = np.concatenate([groups[g] for g in pick])
    if yt[ii].sum() > 0:
        boots.append([roc_auc_score(yt[ii], pt[ii]), average_precision_score(yt[ii], pt[ii]), brier_score_loss(yt[ii], pt[ii])])
boots = np.array(boots)
print("\nBlock bootstrap by calendar week (500 reps), test set, 95% intervals:")
for j, n_ in enumerate(["ROC-AUC", "PR-AUC", "Brier"]):
    print(f"  {n_}: {np.percentile(boots[:, j], 2.5):.4f} to {np.percentile(boots[:, j], 97.5):.4f}")

# Test evaluation
title("Q5. Final statistical model on the held-out test set")
m_stat = metrics(y_test, p_te_final, thr)
n_te = len(y_test)
print(f"Decision threshold (largest value that catches at least 50% of heavy days on the validation block only): {thr:.4f}")
rows = [{"model": "Baseline 1: constant", **metrics(y_test, p_prior_test)},
        {"model": "Baseline 2: seasonal climatology", **metrics(y_test, p_clim_test, thr_clim)},
        {"model": "Baseline 3: persistence", **metrics(y_test, p_persist_test, thr_persist)},
        {"model": "Statistical model (logistic)", **m_stat}]
print(pd.DataFrame(rows).round(4).to_string(index=False))
op = []
for t_ in sorted(set([0.03, 0.05, 0.075, 0.10, 0.15, 0.20, round(thr, 4)])):
    yh_ = (p_te_final.values >= t_).astype(int)
    op.append({"threshold": t_, "alert_rate": yh_.mean(), "events_caught": int(((yh_ == 1) & (y_test.values == 1)).sum()),
               "total_events": int(y_test.sum()), "recall": recall_score(y_test, yh_), "precision": precision_score(y_test, yh_, zero_division=0),
               "false_alarms": int(((yh_ == 1) & (y_test.values == 0)).sum())})
print("\nOperating points on the test set (the validation-chosen threshold is included):")
print(pd.DataFrame(op).round(4).to_string(index=False))
yh = (p_te_final >= thr).astype(int)
print("\nConfusion matrix (rows = actual 0/1, columns = predicted 0/1):\n", confusion_matrix(y_test, yh))
print(f"Test log-likelihood = {-log_loss(y_test, np.clip(p_te_final, 1e-6, 1 - 1e-6)) * n_te:.1f}")
a_f, b_f = ic(res_int_plain if USE_INT else res_base_plain)
print(f"Training AIC = {a_f:.1f}, BIC = {b_f:.1f}")
print("Why these metrics: the outcome is rare (about 3-4%), so accuracy is misleading. ROC-AUC measures ranking, "
      "PR-AUC and F1 focus on the rare class, Brier and log-loss judge the probabilities, and AIC/BIC compare "
      "the nested statistical specifications. RMSE/MAE are not used because the outcome is binary.")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for lab, p in [("Statistical model", p_te_final), ("Seasonal climatology", p_clim_test)]:
    f_, t_, _ = roc_curve(y_test, p)
    ax[0].plot(f_, t_, label=f"{lab} (AUC {roc_auc_score(y_test, p):.3f})")
    pr_, rc_, _ = precision_recall_curve(y_test, p)
    ax[1].plot(rc_, pr_, label=lab)
ax[0].plot([0, 1], [0, 1], "k--")
ax[0].set_title("ROC (test)")
ax[0].legend()
ax[1].axhline(y_test.mean(), color="k", ls="--")
ax[1].set_title("Precision-recall (test)")
ax[1].set_xlabel("Recall")
ax[1].legend()
save_fig("fig9_roc_pr")

# Saving artefacts
out = test[["district", "date", "target_date"]].copy()
out["y"] = y_test.values
out["p_prior"], out["p_season"], out["p_persist"] = p_prior_test, p_clim_test, p_persist_test
out["p_stat"] = p_te_final.values
out.to_csv("test_predictions.csv", index=False)
json.dump({"seed": SEED, "test_start": str(cut.date()), "train_end": str((cut - 2 * DAY).date()),
           "validation_start": str(vcut.date()), "validation_gap_days": 1, "threshold_stat": thr,
           "interaction_used": USE_INT, "formula": f_final},
          open("split_info.json", "w"), indent=2)
pkg = {"formula": f_final, "params": res_final.params, "threshold": thr, "interaction": USE_INT, "use_log_rain": USE_LOG,
       "units": units, "hum_ref": HUM_REF, "note": "hum10 = humidity/10 - hum_ref; rain1, prior6 per 10 mm; dpres in hPa", "target": "heavy_next (>= 20 mm tomorrow)", "split": {"test_start": str(cut.date())}}
pkg["cov_params"] = res_final.cov_params()
pkg["params_dict"] = {k: float(v) for k, v in res_final.params.items()}
pkg["how_to_predict"] = ("probability = 1 / (1 + exp(-(sum of params_dict[name] * value))); the Intercept has value 1; "
                         "rain1_log = log(1 + rain today mm), prior6_log = log(1 + rain over previous 6 days mm), "
                         "hum10 = humidity/10 - hum_ref, dpres in hPa, season dummies for the target day (Dec-Feb is the reference)")
with open(f"{ACCESS}_Stat_model.pkl", "wb") as fh:
    pickle.dump(pkg, fh)
print(f"\nSaved {ACCESS}_Stat_model.pkl, split_info.json, test_predictions.csv, sensitivity_table.csv, figures/.")
