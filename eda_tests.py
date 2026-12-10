"""
GROUP C MAGALA MUHUSINU     MBUYA CHRISTINE FRIDAH
Part A, Q4: EDA and hypothesis tests
Input : {ACCESS}_clean.csv
Output: printed results + figures/ folder (PNG)

"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

ACCESS = "B40820_B36111"
os.makedirs("figures", exist_ok=True)
df = pd.read_csv(f"{ACCESS}_clean.csv", parse_dates=["date"])
df["target_date"] = df["date"] + pd.Timedelta(days=1)
print("Loaded:", df.shape)


def save(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png", dpi=150)
    plt.close()


# ---------- 1. Outcome and class balance ----------
print("\n=== 1. Class balance (heavy_next) ===")
vc = df["heavy_next"].value_counts().sort_index()
print(vc.to_string())
print(f"Heavy-day rate: {df['heavy_next'].mean():.2%}  | imbalance ratio {vc[0] / vc[1]:.1f}:1")

# ---------- 2. Continuous variables ----------
print("\n=== 2. Continuous variables: skewness and normality ===")
cont = ["rain_next", "rain_roll7", "temp", "humidity", "wind", "pressure", "solar", "pressure_change"]
rows = []
for c in cont:
    x = df[c].dropna()
    sh = stats.shapiro(x.sample(5000, random_state=42))
    k2 = stats.normaltest(x)
    rows.append({"variable": c, "mean": x.mean(), "median": x.median(), "sd": x.std(),
                 "skew": stats.skew(x), "kurtosis": stats.kurtosis(x),
                 "shapiro_p(n=5000)": sh.pvalue, "dagostino_p": k2.pvalue})
print(pd.DataFrame(rows).round(4).to_string(index=False))
print(f"\nrain_next: exactly 0 mm = {(df['rain_next'] == 0).mean():.1%}, "
      f"< 1 mm = {(df['rain_next'] < 1).mean():.1%}, >= 20 mm = {(df['rain_next'] >= 20).mean():.1%}")

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].hist(df["rain_next"].clip(upper=60), bins=60)
ax[0].set_title("Rainfall on target day (mm, clipped at 60)")
ax[1].hist(np.log1p(df["rain_next"]), bins=60)
ax[1].set_title("log(1 + rainfall)")
stats.probplot(df["rain_next"], dist="norm", plot=ax[2])
ax[2].set_title("Q-Q plot, rainfall")
save("fig1_rainfall_distribution")

fig, ax = plt.subplots(2, 3, figsize=(14, 7))
for a, c in zip(ax.ravel(), ["temp", "humidity", "wind", "pressure", "solar", "pressure_change"]):
    stats.probplot(df[c], dist="norm", plot=a)
    a.set_title(f"Q-Q: {c}")
save("fig2_qq_other_variables")

# ---------- 3. Count variable: heavy days per district-month ----------
print("\n=== 3. Count variable: heavy-rain days per district-month ===")
df["ym"] = df["target_date"].dt.to_period("M")
cnt = df.groupby(["district", "ym"])["heavy_next"].sum()
m, v = cnt.mean(), cnt.var()
print(f"mean = {m:.3f}, variance = {v:.3f}, variance/mean = {v / m:.2f} (1 = Poisson)")
print(f"zero months = {(cnt == 0).mean():.1%}")
print("Frequency table:\n", cnt.value_counts().sort_index().to_string())
plt.figure(figsize=(7, 4))
cnt.value_counts().sort_index().plot(kind="bar")
plt.title("Heavy-rain days per district-month")
plt.xlabel("count")
save("fig3_count_distribution")

# ---------- 4. Relationships ----------
print("\n=== 4. Relationships (Spearman) ===")
num = ["heavy_next", "rain_lag1", "rain_lag2", "rain_roll3", "rain_roll7",
       "humidity_lag1", "pressure_lag1", "pressure_change", "temp", "wind", "solar", "elevation"]
corr = df[num].corr(method="spearman")
print(corr["heavy_next"].drop("heavy_next").sort_values(ascending=False).round(3).to_string())
plt.figure(figsize=(9, 7))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.xticks(range(len(num)), num, rotation=90)
plt.yticks(range(len(num)), num)
plt.colorbar()
plt.title("Spearman correlation")
save("fig4_correlation_heatmap")

print("\nMeans by next-day heavy rain (0/1):")
print(df.groupby("heavy_next")[["rain_lag1", "rain_roll7", "humidity_lag1", "pressure_change", "temp", "wind"]]
      .mean().round(3).to_string())

fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, c in zip(ax, ["rain_roll7", "humidity_lag1", "pressure_change"]):
    df.boxplot(column=c, by="heavy_next", ax=a)
    a.set_title(c)
    a.set_xlabel("heavy_next")
plt.suptitle("")
save("fig5_features_by_outcome")

rate_d = df.groupby("district")["heavy_next"].mean().sort_values()
rate_s = df.groupby("season_next")["heavy_next"].mean()
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
rate_d.plot(kind="barh", ax=ax[0], title="Heavy-day rate by district")
rate_s.plot(kind="bar", ax=ax[1], title="Heavy-day rate by season")
save("fig6_rates")

# ---------- 5. Anomalies ----------
print("\n=== 5. Anomalies ===")
q1, q3 = df["rain_next"].quantile([0.25, 0.75])
iqr = q3 - q1
print(f"IQR outliers (> Q3 + 1.5 IQR = {q3 + 1.5 * iqr:.1f} mm): {(df['rain_next'] > q3 + 1.5 * iqr).mean():.1%}")
print("Days above 100 mm:", int((df["rain_next"] > 100).sum()))
print("Top 10 rainfall days:")
print(df.nlargest(10, "rain_next")[["district", "target_date", "rain_next", "rain_next_era5"]].round(1).to_string(index=False))
dis = (df["rain_next"] - df["rain_next_era5"]).abs()
print(f"POWER vs ERA5 differ by > 20 mm on {(dis > 20).mean():.2%} of days")

# ---------- 6. Hypothesis tests ----------
alpha = 0.05


def flag(p_param, p_nonparam):
    if (p_param < alpha) != (p_nonparam < alpha):
        print("  >>> PARAMETRIC AND NON-PARAMETRIC TESTS DISAGREE <<<")
    else:
        print("  Both tests lead to the same decision.")


print("\n=== 6. Hypothesis tests (alpha = 0.05) ===")

# H1: rainfall, rainy vs dry season (target-day season)
print("\nH1: rainfall differs between rainy and dry seasons")
city = df.groupby(["target_date", "rainy_season_label"])["rain_next"].mean().reset_index()
a = city.loc[city["rainy_season_label"] == "rainy", "rain_next"]
b = city.loc[city["rainy_season_label"] == "dry", "rain_next"]
t = stats.ttest_ind(a, b, equal_var=False)
u = stats.mannwhitneyu(a, b, alternative="two-sided")
print(f"  Daily mean across districts: n_rainy={len(a)}, n_dry={len(b)}")
print(f"  mean rainy={a.mean():.2f}, dry={b.mean():.2f} | median rainy={a.median():.2f}, dry={b.median():.2f}")
print(f"  Welch t = {t.statistic:.2f}, p = {t.pvalue:.2e} | Mann-Whitney U p = {u.pvalue:.2e}")
flag(t.pvalue, u.pvalue)
a2 = df.loc[df["rainy_season_next"] == 1, "rain_next"]
b2 = df.loc[df["rainy_season_next"] == 0, "rain_next"]
t2 = stats.ttest_ind(a2, b2, equal_var=False)
u2 = stats.mannwhitneyu(a2, b2, alternative="two-sided")
print(f"  Robustness, district-days: Welch p = {t2.pvalue:.2e}, Mann-Whitney p = {u2.pvalue:.2e}")

# H2: heavy-day frequency, highland vs lowland
print("\nH2: heavy-day frequency differs between highland and lowland districts")
tab = pd.crosstab(df["highland"], df["heavy_next"])
chi = stats.chi2_contingency(tab)
print("  Contingency table (rows lowland=0/highland=1):\n", tab.to_string())
print(f"  Pooled chi-square p = {chi[1]:.3f} (assumes independent days, so p-values are optimistic)")
dist = df.groupby(["district", "highland"])["heavy_next"].mean().reset_index()
hi = dist.loc[dist["highland"] == 1, "heavy_next"]
lo = dist.loc[dist["highland"] == 0, "heavy_next"]
u3 = stats.mannwhitneyu(hi, lo, alternative="two-sided")
print(f"  District-level (n = {len(hi)} vs {len(lo)}): mean highland={hi.mean():.4f}, lowland={lo.mean():.4f}, "
      f"Mann-Whitney p = {u3.pvalue:.3f}")
print("  Districts by group:\n", dist.sort_values("highland").to_string(index=False))

# H3: first vs second rainy season
print("\nH3: heavy-day frequency differs between Mar-May and Sep-Nov")
sub = df[df["season_next"].isin(["MAM", "SON"])]
tab3 = pd.crosstab(sub["season_next"], sub["heavy_next"])
chi3 = stats.chi2_contingency(tab3)
print(tab3.to_string())
print(f"  Pooled chi-square p = {chi3[1]:.4f}")
x = sub.loc[sub["season_next"] == "MAM", "rain_next"]
y = sub.loc[sub["season_next"] == "SON", "rain_next"]
t3 = stats.ttest_ind(x, y, equal_var=False)
u4 = stats.mannwhitneyu(x, y, alternative="two-sided")
print(f"  Rainfall: mean MAM={x.mean():.2f}, SON={y.mean():.2f} | Welch p = {t3.pvalue:.4f}, Mann-Whitney p = {u4.pvalue:.4f}")
flag(t3.pvalue, u4.pvalue)
sub = sub.assign(year_next=sub["target_date"].dt.year)
yr = (sub.groupby(["district", "year_next", "season_next"])["heavy_next"].mean()
         .unstack("season_next").dropna())
w = stats.wilcoxon(yr["MAM"], yr["SON"])
print(f"  Paired district-year rates (n = {len(yr)}): mean MAM={yr['MAM'].mean():.4f}, SON={yr['SON'].mean():.4f}, "
      f"Wilcoxon p = {w.pvalue:.4f}")
groups = [g["rain_next"].values for _, g in df.groupby("season_next")]
kw = stats.kruskal(*groups)
print(f"  Kruskal-Wallis across 4 seasons (rainfall): H = {kw.statistic:.1f}, p = {kw.pvalue:.2e}")

print("\nDone. Figures saved in the figures/ folder.")
