"""
GROUP C: MAGALA MUHUSINU     MBUYA CHRISTINE FRIDAY
Part B, Milestone 3: Machine learning 
Needs (from stat_model.py): {ACCESS}_clean.csv, split_info.json, test_predictions.csv,
                            {ACCESS}_Stat_model.pkl
Output: printed results, figures/, {ACCESS}_ML_model.pkl, {ACCESS}_recommended_model.pkl,
        ml_predictions.csv, ablation_table.csv, final_comparison.csv

Run:  python ml_model.py > ml_log.txt    
"""
import os
import json
import pickle
import time
import warnings
from functools import partial

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif, SelectFromModel
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV, cross_validate
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss, log_loss,
                             precision_score, recall_score, f1_score, precision_recall_curve,
                             roc_curve, confusion_matrix)
import statsmodels.api as sm

warnings.filterwarnings("ignore")
ACCESS = "B40820_B36111"
SEED = 42
FAST = os.environ.get("ML_FAST") == "1"      # only used for a quick smoke test
rng = np.random.default_rng(SEED)
np.random.seed(SEED)
os.makedirs("figures", exist_ok=True)
DAY = pd.Timedelta(days=1)
T0 = time.perf_counter()


def title(s):
    print("\n" + "=" * 78 + f"\n{s}\n" + "=" * 78)


def save_fig(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png", dpi=150)
    plt.close()


# ------------------------------------------------------------------ data and the SAME split as the statistical model
info = json.load(open("split_info.json"))
df = pd.read_csv(f"{ACCESS}_clean.csv", parse_dates=["date"])
df = df.sort_values(["date", "district"]).reset_index(drop=True)
df["month_sin"] = np.sin(2 * np.pi * (df["date"] + DAY).dt.month / 12)
df["month_cos"] = np.cos(2 * np.pi * (df["date"] + DAY).dt.month / 12)
for s_ in ["DJF", "JJA", "MAM", "SON"]:
    df[f"season_{s_}"] = (df["season_next"] == s_).astype(int)

test_start, vstart = pd.Timestamp(info["test_start"]), pd.Timestamp(info["validation_start"])
train_all = df[df["date"] <= test_start - 2 * DAY].copy()
test = df[df["date"] >= test_start].copy()
fit_part = train_all[train_all["date"] <= vstart - 2 * DAY]
val_part = train_all[train_all["date"] >= vstart]
preds = pd.read_csv("test_predictions.csv", parse_dates=["date", "target_date"])
test = test.merge(preds[["district", "date", "p_prior", "p_season", "p_persist", "p_stat"]],
                  on=["district", "date"], how="left", validate="one_to_one")
assert len(test) == len(preds) and test["p_stat"].notna().all(), "Test rows differ from the statistical model's test set"
assert int(test["heavy_next"].sum()) == int(preds["y"].sum()), "Outcome mismatch with test_predictions.csv"
print(f"Train rows {len(train_all)}, test rows {len(test)}; identical test rows to the statistical model: yes")

FEATS = ["rain_lag1", "rain_lag2", "rain_roll3", "rain_roll7", "humidity_lag1", "pressure_lag1",
         "pressure_change", "temp", "wind", "solar", "elevation",
         "season_DJF", "season_JJA", "season_MAM", "season_SON", "month_sin", "month_cos"]
RAIN = ["rain_lag1", "rain_lag2", "rain_roll3", "rain_roll7"]
X_tr, y_tr = train_all[FEATS], train_all["heavy_next"].values
X_fit, y_fit = fit_part[FEATS], fit_part["heavy_next"].values
X_val, y_val = val_part[FEATS], val_part["heavy_next"].values
X_te, y_te = test[FEATS], test["heavy_next"].values
n_districts = df["district"].nunique()
tscv = TimeSeriesSplit(n_splits=5, gap=2 * n_districts)     # gap of two days between train and validation folds


def metrics(y, p, thr=None):
    out = {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
           "brier": brier_score_loss(y, p), "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))}
    if thr is not None:
        yh = (np.asarray(p) >= thr).astype(int)
        out.update(threshold=thr, precision=precision_score(y, yh, zero_division=0),
                   recall=recall_score(y, yh), f1=f1_score(y, yh), alert_rate=yh.mean())
    return out


def threshold_for_recall(y, p, target=0.5):
    prec, rec, thr = precision_recall_curve(y, p)
    ok = np.where(rec[:-1] >= target)[0]
    if len(ok):
        return float(thr[ok[-1]])
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[int(np.nanargmax(f1[:-1]))])


def top_rate(y, p, rate):
    k = max(int(rate * len(y)), 1)
    idx = np.argsort(-np.asarray(p), kind="stable")[:k]
    caught = int(np.asarray(y)[idx].sum())
    return {"alert_rate": rate, "alerts": k, "events_caught": caught, "recall": caught / max(int(np.sum(y)), 1),
            "precision": caught / k}


#  model factory
def make_model(name, params=None, selector=None, feats=None, n_jobs=1, seed=SEED):
    feats = list(feats or FEATS)
    params = dict(params or {})
    steps = []
    if name == "logreg":
        rain = [f for f in RAIN if f in feats]
        rest = [f for f in feats if f not in rain]
        prep = ColumnTransformer([
            ("rain", Pipeline([("log", FunctionTransformer(np.log1p)), ("sc", StandardScaler())]), rain),
            ("rest", StandardScaler(), rest)])
        steps.append(("prep", prep))
    if selector == "mi":
        steps.append(("sel", SelectKBest(partial(mutual_info_classif, random_state=seed), k=min(8, len(feats)))))
    elif selector == "embedded":
        steps.append(("sel", SelectFromModel(RandomForestClassifier(n_estimators=100, min_samples_leaf=10,
                                                                    random_state=seed, n_jobs=n_jobs), threshold="median")))
    if name == "logreg":
        clf = LogisticRegression(max_iter=3000, **params)
    elif name == "rf":
        clf = RandomForestClassifier(random_state=seed, n_jobs=n_jobs, **{"n_estimators": 200, **params})
    else:
        clf = HistGradientBoostingClassifier(random_state=seed, **params)
    steps.append(("clf", clf))
    return Pipeline(steps)


DEFAULTS = {"logreg": {"C": 1.0},
            "rf": {"n_estimators": 200, "min_samples_leaf": 10, "max_depth": 8},
            "hgb": {"learning_rate": 0.05, "max_depth": 3, "max_iter": 200}}
LABEL = {"logreg": "Penalised logistic regression", "rf": "Random forest (bagging ensemble)",
         "hgb": "Gradient boosting (boosting ensemble)"}
SCORING = {"ap": "average_precision", "auc": "roc_auc", "brier": "neg_brier_score"}


def cv_eval(pipe, X=X_tr, y=y_tr):
    r = cross_validate(pipe, X, y, cv=tscv, scoring=SCORING, n_jobs=-1)
    return {"cv_pr_auc": r["test_ap"].mean(), "cv_pr_sd": r["test_ap"].std(), "cv_roc_auc": r["test_auc"].mean(),
            "cv_brier": -r["test_brier"].mean(), "fit_sec": r["fit_time"].mean()}


# model training
title("Q6. Three ML models with default settings (expanding-window time CV on training data)")
print(f"Features ({len(FEATS)}): {FEATS}")
print("Metric for model selection: PR-AUC (average precision), because heavy-rain days are rare (about 3-4%).")
rows = []
for nm in ["logreg", "rf", "hgb"]:
    r = cv_eval(make_model(nm, DEFAULTS[nm]))
    rows.append({"model": LABEL[nm], "key": nm, **r})
q6 = pd.DataFrame(rows)
print(q6.drop(columns="key").round(4).to_string(index=False))
best_default = q6.sort_values("cv_pr_auc", ascending=False).iloc[0]["key"]
print("Best default model on time-CV PR-AUC:", LABEL[best_default])

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(q6["model"].str.split(" \\(").str[0], q6["cv_pr_auc"], yerr=q6["cv_pr_sd"])
ax.axhline(train_all["heavy_next"].mean(), color="k", ls="--", label="prevalence")
ax.set_ylabel("Time-CV PR-AUC")
ax.legend()
plt.xticks(rotation=15)
save_fig("fig11_ml_model_comparison")

title("Q6b. Feature selection (done inside each CV fold, so no leakage)")
mi = pd.Series(mutual_info_classif(X_tr, y_tr, random_state=SEED), index=FEATS).sort_values(ascending=False)
rf_imp = pd.Series(RandomForestClassifier(n_estimators=200, min_samples_leaf=10, max_depth=8, random_state=SEED,
                                          n_jobs=-1).fit(X_tr, y_tr).feature_importances_, index=FEATS).sort_values(ascending=False)
print("Filter scores (mutual information with the outcome, training data):\n", mi.round(4).to_string())
print("\nEmbedded scores (random-forest importance, training data):\n", rf_imp.round(4).to_string())
n_emb = int(SelectFromModel(RandomForestClassifier(n_estimators=100, min_samples_leaf=10, random_state=SEED, n_jobs=-1),
                            threshold="median").fit(X_tr, y_tr).get_support().sum())
sel_rows = []
for lab, sel, nfeat in [("All features", None, len(FEATS)), ("Filter: mutual information, top 8", "mi", 8),
                        ("Embedded: random-forest importance >= median", "embedded", n_emb)]:
    r = cv_eval(make_model(best_default, DEFAULTS[best_default], selector=sel))
    sel_rows.append({"variant": lab, "key": sel, "n_features": nfeat, **r})
sel_tab = pd.DataFrame(sel_rows)
print(f"\nModel used for the comparison: {LABEL[best_default]}")
print(sel_tab.drop(columns="key").round(4).to_string(index=False))
best_ap = sel_tab["cv_pr_auc"].max()
ok = sel_tab[sel_tab["cv_pr_auc"] >= best_ap - 0.003].sort_values("n_features")
SEL = ok.iloc[0]["key"]
SEL = None if (SEL is None or (isinstance(SEL, float) and np.isnan(SEL))) else SEL
print("Decision: use the smallest feature set within 0.003 PR-AUC of the best ->",
      sel_tab.loc[sel_tab["key"].fillna("none") == (SEL or "none"), "variant"].iloc[0])

print("\nQ6c. Computational cost, interpretability, scalability")
print(q6[["model", "fit_sec"]].round(3).to_string(index=False), "(seconds per fit, one CV fold)")
print("Interpretability: logistic regression gives coefficients; forests and boosting give only importances, "
      "so individual predictions are harder to explain to the officer.")
print("Scalability: logistic regression and histogram boosting scale roughly linearly with rows; random forest cost "
      "grows with trees and depth. Ten districts over seven years is small for all three; more districts or "
      "hourly data would favour boosting and logistic regression.")

#  hyperparameter optimisation
title("Q7. Hyperparameter search (RandomizedSearchCV, time-ordered CV on training data only)")
print("Validation strategy: TimeSeriesSplit (5 expanding folds, 2-day gap). Random K-Fold would mix neighbouring "
      "days across folds and leak; GroupKFold by district ignores time order.")
SPACES = {
    "logreg": ({"clf__C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]}, 10),
    "rf": ({"clf__n_estimators": [200, 400], "clf__max_depth": [4, 6, 8, 12, None],
            "clf__min_samples_leaf": [5, 10, 20, 40], "clf__max_features": ["sqrt", 0.5, 0.8]}, 12),
    "hgb": ({"clf__learning_rate": [0.03, 0.05, 0.1, 0.2], "clf__max_iter": [100, 200, 300],
             "clf__max_depth": [2, 3, 4, 6], "clf__max_leaf_nodes": [8, 15, 31],
             "clf__min_samples_leaf": [20, 50, 100], "clf__l2_regularization": [0.0, 0.1, 1.0, 10.0]}, 15),
}
if FAST:
    SPACES["rf"] = ({"clf__n_estimators": [50], "clf__max_depth": [4, 6], "clf__min_samples_leaf": [10, 20]}, 2)
    SPACES["hgb"] = ({"clf__learning_rate": [0.1], "clf__max_iter": [50], "clf__max_depth": [3]}, 1)
    SPACES["logreg"] = ({"clf__C": [0.1, 1]}, 2)

tuned = {}
t_rows = []
for nm in ["logreg", "rf", "hgb"]:
    space, n_iter = SPACES[nm]
    print(f"\n{LABEL[nm]}: search space = {space}")
    t_start = time.perf_counter()
    search = RandomizedSearchCV(make_model(nm, DEFAULTS[nm], selector=SEL), space, n_iter=n_iter, scoring="average_precision",
                                cv=tscv, n_jobs=-1, random_state=SEED, refit=False, return_train_score=True)
    search.fit(X_tr, y_tr)
    bi = search.best_index_
    cvr = search.cv_results_
    best = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
    default_ap = cv_eval(make_model(nm, DEFAULTS[nm], selector=SEL))["cv_pr_auc"]
    tuned[nm] = {"params": best, "cv_ap": cvr["mean_test_score"][bi], "train_ap": cvr["mean_train_score"][bi],
                 "default_ap": default_ap}
    t_rows.append({"model": LABEL[nm], "best_params": str(best), "default_cv_pr_auc": default_ap,
                   "tuned_cv_pr_auc": cvr["mean_test_score"][bi], "gain": cvr["mean_test_score"][bi] - default_ap,
                   "train_pr_auc": cvr["mean_train_score"][bi],
                   "train_minus_cv": cvr["mean_train_score"][bi] - cvr["mean_test_score"][bi],
                   "search_min": (time.perf_counter() - t_start) / 60})
t_tab = pd.DataFrame(t_rows)
print("\n", t_tab.round(4).to_string(index=False))
print("Bias-variance: a large train-minus-CV gap means the model memorises training days (high variance); "
      "a small gap with low scores means high bias.")
best_ml = max(tuned, key=lambda k: tuned[k]["cv_ap"])
print("Best tuned ML model (highest CV PR-AUC, training data only):", LABEL[best_ml])

# threshold on the validation block only, then final fits on all training data
title("Final fits, thresholds and test predictions")
thr, test_p, cost = {}, {}, {}
for nm in ["logreg", "rf", "hgb"]:
    m_fit = make_model(nm, tuned[nm]["params"], selector=SEL, n_jobs=-1).fit(X_fit, y_fit)
    thr[nm] = threshold_for_recall(y_val, m_fit.predict_proba(X_val)[:, 1])
    t1 = time.perf_counter()
    final = make_model(nm, tuned[nm]["params"], selector=SEL, n_jobs=-1).fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t1
    t2 = time.perf_counter()
    test_p[nm] = final.predict_proba(X_te)[:, 1]
    cost[nm] = {"fit_sec": fit_s, "predict_ms_per_1000": (time.perf_counter() - t2) / len(X_te) * 1e6}
    tuned[nm]["final"] = final
    print(f"{LABEL[nm]}: threshold {thr[nm]:.4f}, fit {fit_s:.1f}s, predict {cost[nm]['predict_ms_per_1000']:.1f} ms per 1000 rows")

pickle.dump({"name": best_ml, "label": LABEL[best_ml], "pipeline": tuned[best_ml]["final"], "features": FEATS,
             "threshold": thr[best_ml], "params": tuned[best_ml]["params"], "selector": SEL,
             "cv_pr_auc": tuned[best_ml]["cv_ap"], "target": "heavy_next (>= 20 mm tomorrow)"},
            open(f"{ACCESS}_ML_model.pkl", "wb"))

# ablation study
title(" Ablation study on the best ML model (retrain after each removal, time-CV PR-AUC on training data)")
bp = tuned[best_ml]["params"]
base_cv = cv_eval(make_model(best_ml, bp, selector=SEL))
print(f"Full model: CV PR-AUC {base_cv['cv_pr_auc']:.4f}, CV ROC-AUC {base_cv['cv_roc_auc']:.4f}")
GROUPS = {"All rainfall features": RAIN, "Humidity": ["humidity_lag1"], "Pressure (level + change)": ["pressure_lag1", "pressure_change"],
          "Wind": ["wind"], "Temperature": ["temp"], "Solar radiation": ["solar"], "Elevation": ["elevation"],
          "Season + month": ["season_DJF", "season_JJA", "season_MAM", "season_SON", "month_sin", "month_cos"]}
ab = []
for f in FEATS:
    feats = [x for x in FEATS if x != f]
    r = cv_eval(make_model(best_ml, bp, selector=SEL, feats=feats), X=train_all[feats])
    ab.append({"removed": f, "kind": "single", "cv_pr_auc": r["cv_pr_auc"], "cv_roc_auc": r["cv_roc_auc"],
               "drop_pr_auc": base_cv["cv_pr_auc"] - r["cv_pr_auc"], "drop_roc_auc": base_cv["cv_roc_auc"] - r["cv_roc_auc"]})
for g, cols in GROUPS.items():
    feats = [x for x in FEATS if x not in cols]
    r = cv_eval(make_model(best_ml, bp, selector=SEL, feats=feats), X=train_all[feats])
    ab.append({"removed": g, "kind": "group", "cv_pr_auc": r["cv_pr_auc"], "cv_roc_auc": r["cv_roc_auc"],
               "drop_pr_auc": base_cv["cv_pr_auc"] - r["cv_pr_auc"], "drop_roc_auc": base_cv["cv_roc_auc"] - r["cv_roc_auc"]})
ab_tab = pd.DataFrame(ab)
ab_tab["rank_by_pr_drop"] = ab_tab.groupby("kind")["drop_pr_auc"].rank(ascending=False).astype(int)
ab_tab.round(4).to_csv("ablation_table.csv", index=False)
for kind in ["single", "group"]:
    print(f"\n{kind.upper()} removals, ranked by PR-AUC lost (positive = the model gets worse without it):")
    print(ab_tab[ab_tab["kind"] == kind].sort_values("drop_pr_auc", ascending=False)
          .drop(columns=["kind", "rank_by_pr_drop"]).round(4).to_string(index=False))
if SEL:
    print("\nNote: the feature selector runs again inside each retrain, so a removed feature can be replaced by a similar one.")
print("\nNote: correlated features (today's rain, 3-day and 7-day totals) can cover for each other, so single "
      "removals understate their value; the group removals show the true contribution.")
srt = ab_tab[ab_tab["kind"] == "group"].sort_values("drop_pr_auc")
plt.figure(figsize=(7, 4))
plt.barh(srt["removed"], srt["drop_pr_auc"])
plt.xlabel("PR-AUC lost when the group is removed")
plt.title("Ablation by feature group")
save_fig("fig12_ablation_groups")

#  final comparison on identical test rows
title("Q9. Baseline vs statistical model vs ML model, identical test rows")
p_ml = test_p[best_ml]
stat_thr = info["threshold_stat"]
rows = []
rows.append({"model": "Baseline: seasonal climatology", **metrics(y_te, test["p_season"].values)})
rows.append({"model": "Baseline: persistence (heavy today)", **metrics(y_te, test["p_persist"].values, 0.5)})
rows.append({"model": "Statistical model (logistic, log rain)", **metrics(y_te, test["p_stat"].values, stat_thr)})
for nm in ["logreg", "rf", "hgb"]:
    tag = " <- best ML" if nm == best_ml else ""
    rows.append({"model": f"ML: {LABEL[nm]}{tag}", **metrics(y_te, test_p[nm], thr[nm])})
final_tab = pd.DataFrame(rows)
print(final_tab.round(4).to_string(index=False))
final_tab.round(4).to_csv("final_comparison.csv", index=False)

print("\nAt equal workload (top x% of days flagged), events caught out of", int(y_te.sum()), "heavy days:")
tr_rows = []
for rate in [0.03, 0.06, 0.13]:
    for lab, p in [("Persistence", test["p_persist"].values), ("Statistical", test["p_stat"].values), (f"ML ({best_ml})", p_ml)]:
        tr_rows.append({"model": lab, **top_rate(y_te, p + 1e-9 * rng.random(len(p)), rate)})
print(pd.DataFrame(tr_rows).round(4).to_string(index=False))

print("\nCalibration on the test set (intercept ideal 0, slope ideal 1):")
for lab, p in [("Statistical", test["p_stat"].values), (f"ML ({best_ml})", p_ml)]:
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    c = sm.Logit(y_te, sm.add_constant(lp)).fit(disp=0)
    print(f"  {lab}: intercept {c.params[0]:.3f}, slope {c.params[1]:.3f}, mean predicted {p.mean():.4f} vs observed {y_te.mean():.4f}")

wk = pd.factorize(test["date"].dt.to_period("W").astype(str))[0]
groups = [np.where(wk == w)[0] for w in np.unique(wk)]
ps_, pm_ = test["p_stat"].values, p_ml
d = []
for _ in range(1000):
    ii = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
    if y_te[ii].sum() == 0:
        continue
    d.append([roc_auc_score(y_te[ii], pm_[ii]) - roc_auc_score(y_te[ii], ps_[ii]),
              average_precision_score(y_te[ii], pm_[ii]) - average_precision_score(y_te[ii], ps_[ii]),
              brier_score_loss(y_te[ii], pm_[ii]) - brier_score_loss(y_te[ii], ps_[ii])])
d = np.array(d)
print("\nPaired block bootstrap by calendar week (1000 reps), ML minus statistical model:")
for j, n_ in enumerate(["ROC-AUC", "PR-AUC", "Brier (negative = ML better)"]):
    print(f"  {n_}: mean {d[:, j].mean():+.4f}, 95% interval {np.percentile(d[:, j], 2.5):+.4f} to {np.percentile(d[:, j], 97.5):+.4f}")
auc_gain, auc_lo = d[:, 0].mean(), np.percentile(d[:, 0], 2.5)
brier_ok = d[:, 2].mean() <= 0.001
ml_wins = bool(auc_gain >= 0.02 and auc_lo > 0 and d[:, 1].mean() > 0 and brier_ok)
print(f"\nRecommendation rule: choose ML only if ROC-AUC gain >= 0.02 with the interval above 0, PR-AUC gain > 0 and "
      f"Brier not worse; otherwise keep the interpretable statistical model.")
print("Result:", "ML model recommended" if ml_wins else "Statistical model recommended (ML gain is not clearly meaningful)")

print("\nCost: ", {k: {a: round(b, 3) for a, b in v.items()} for k, v in cost.items()})

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
for lab, p in [("Seasonal climatology", test["p_season"].values), ("Statistical", ps_), (f"ML ({best_ml})", pm_)]:
    f_, t_, _ = roc_curve(y_te, p)
    ax[0].plot(f_, t_, label=f"{lab} ({roc_auc_score(y_te, p):.3f})")
    pr_, rc_, _ = precision_recall_curve(y_te, p)
    ax[1].plot(rc_, pr_, label=f"{lab} ({average_precision_score(y_te, p):.3f})")
ax[0].plot([0, 1], [0, 1], "k--")
ax[0].set_title("ROC (test)")
ax[0].legend()
ax[1].axhline(y_te.mean(), color="k", ls="--")
ax[1].set_title("Precision-recall (test)")
ax[1].set_xlabel("Recall")
ax[1].legend()
for lab, p in [("Statistical", ps_), (f"ML ({best_ml})", pm_)]:
    dd = pd.DataFrame({"y": y_te, "p": p})
    dd["bin"] = pd.qcut(dd["p"], 10, duplicates="drop")
    g = dd.groupby("bin", observed=True).agg(p=("p", "mean"), y=("y", "mean"))
    ax[2].plot(g["p"], g["y"], "o-", label=lab)
mx = ax[2].get_xlim()[1]
ax[2].plot([0, mx], [0, mx], "k--")
ax[2].set_title("Calibration (test deciles)")
ax[2].set_xlabel("Mean predicted")
ax[2].set_ylabel("Observed rate")
ax[2].legend()
save_fig("fig13_final_comparison")

#  saving 
out = test[["district", "date"]].copy()
out["target_date"] = out["date"] + DAY
out["y"] = y_te
out["p_season"], out["p_persist"], out["p_stat"] = test["p_season"].values, test["p_persist"].values, ps_
out["p_logreg"], out["p_rf"], out["p_hgb"], out["p_ml"] = test_p["logreg"], test_p["rf"], test_p["hgb"], pm_
out.to_csv("ml_predictions.csv", index=False)

if ml_wins:
    rec = {"type": "ml", "model_name": LABEL[best_ml], "pipeline": tuned[best_ml]["final"], "features": FEATS,
           "threshold": thr[best_ml], "target": "heavy_next (>= 20 mm tomorrow)"}
else:
    try:
        rec = pickle.load(open(f"{ACCESS}_Stat_model.pkl", "rb"))
        rec["type"] = "stat"
    except Exception as e:
        print("Could not load the statistical model package:", e, "-> rerun stat_model.py, then ml_model.py")
        rec = {"type": "stat", "note": "load B40820_B40130_Stat_model.pkl directly"}
with open(f"{ACCESS}_recommended_model.pkl", "wb") as fh:
    pickle.dump(rec, fh)
print(f"\nSaved {ACCESS}_ML_model.pkl, {ACCESS}_recommended_model.pkl (type = {rec['type']}), ml_predictions.csv, "
      f"ablation_table.csv, final_comparison.csv, figures/.  Total run time {(time.perf_counter() - T0) / 60:.1f} min")
