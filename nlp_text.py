"""
GROUP C   MAGALA MUHUSINU MBUYA CHRISTINE FRIDAH
Part C, Milestone 4 : text preprocessing, TF-IDF, K-means themes,
and an indirect link to the structured rainfall data.
Input : {ACCESS}_text.csv (title, url, date, source), {ACCESS}_clean.csv
Output: printed results, figures/, text_themes.csv, {ACCESS}_text_model.pkl

Run:  python -m pip install nltk scikit-learn
      python nlp_text.py > nlp_log.txt
"""
import os
import re
import pickle
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")
ACCESS = "B40820_B36111"
SEED = 42
os.makedirs("figures", exist_ok=True)

try:
    from nltk.stem import PorterStemmer
    _ps = PorterStemmer()
    stem = _ps.stem
    STEMMER = "Porter stemmer (NLTK)"
except Exception:
    def stem(w):
        for suf in ("ings", "ing", "edly", "ed", "es", "s"):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                return w[: -len(suf)]
        return w
    STEMMER = "simple suffix stripper (NLTK not installed)"


def title(s):
    print("\n" + "=" * 78 + f"\n{s}\n" + "=" * 78)


def save_fig(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png", dpi=150)
    plt.close()


#  Loading
raw = pd.read_csv(f"{ACCESS}_text.csv")
raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
raw = raw.dropna(subset=["title", "date"]).reset_index(drop=True)
print(f"Loaded {len(raw)} headlines, {raw['date'].min().date()} to {raw['date'].max().date()}")

# Preprocessing
title("Q1. Text preprocessing (each step justified)")
NEGATIONS = {"no", "not", "nor", "never", "none", "nobody", "nothing", "neither", "cannot", "without"}
STOP = (set(ENGLISH_STOP_WORDS) - NEGATIONS) | {"uganda", "ugandan", "ugandans", "kampala"}


def strip_source(t):
    t = re.sub(r"\s+[-|\u2013\u2014]\s+[^-|\u2013\u2014]{2,60}$", "", str(t))   # Google News appends " - Source"
    return t.strip()


def clean_title(t):
    t = strip_source(t).lower()
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = t.replace("\u2019", "'")
    t = re.sub(r"n't\b", " not", t)                    
    return t


def tokens(t):
    return [w for w in re.findall(r"[a-z]+", clean_title(t)) if len(w) > 1]


raw["clean"] = raw["title"].map(clean_title)
n0 = len(raw)
dedup = raw.drop_duplicates(subset="clean").reset_index(drop=True)
print(f"Removed {n0 - len(dedup)} duplicate headlines (same story syndicated by several outlets); {len(dedup)} remain.")
if len(dedup) < 300:
    print("WARNING: fewer than 300 documents remain. Widen the collection query.")

stem_words = {}
docs, n_tok_raw, n_tok_kept, neg_docs = [], [], [], 0
for t in dedup["title"]:
    tk = tokens(t)
    n_tok_raw.append(len(tk))
    kept = [w for w in tk if w not in STOP]
    n_tok_kept.append(len(kept))
    neg_docs += int(any(w in NEGATIONS for w in kept))
    st = []
    for w in kept:
        s = stem(w)
        stem_words.setdefault(s, Counter())[w] += 1
        st.append(s)
    docs.append(" ".join(st))
dedup["doc"] = docs
dedup = dedup[dedup["doc"].str.len() > 0].reset_index(drop=True)
stem_to_word = {s: c.most_common(1)[0][0] for s, c in stem_words.items()}

print("Steps and why:")
print("  1. Lower-case, remove URLs and the appended source name: the outlet name is not content and would "
      "create fake themes.")
print("  2. Tokenise on letters only: headlines are short and numbers/punctuation add noise.")
print("  3. Remove stop words but KEEP negations (no, not, never, without ...): 'no deaths' and 'deaths' differ.")
print("     Also removed the words uganda, ugandan and kampala: they occur in nearly every headline.")
print(f"  4. Stemming ({STEMMER}) instead of lemmatising: it needs no corpus download, is fast, and merges "
      "flood / floods / flooding, which matters for short headlines.")
print(f"Tokens per headline: {np.mean(n_tok_raw):.1f} before stop-word removal, {np.mean(n_tok_kept):.1f} after.")
print(f"Headlines keeping at least one negation word: {neg_docs} ({neg_docs / len(dedup):.1%}).")
print("Example before -> after:")
for i in range(3):
    print("  ", dedup.loc[i, "title"][:90], "->", dedup.loc[i, "doc"][:90])

tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.5, sublinear_tf=True)
X = tfidf.fit_transform(dedup["doc"])
feat = tfidf.get_feature_names_out()
disp = lambda term: " ".join(stem_to_word.get(p, p) for p in term.split())
print(f"\nRepresentation: TF-IDF with unigrams and bigrams (min_df=3, max_df=0.5, sublinear tf).")
print("Why TF-IDF over plain Bag of Words: it down-weights words that appear in many headlines and keeps "
      "rarer, more informative ones; bigrams keep phrases such as 'heavy rain'.")
print(f"Matrix: {X.shape[0]} documents x {X.shape[1]} terms, {1 - X.nnz / (X.shape[0] * X.shape[1]):.1%} sparse.")
top = np.asarray(X.mean(axis=0)).ravel().argsort()[::-1][:20]
print("Highest mean TF-IDF terms:", ", ".join(disp(feat[i]) for i in top))

# Clustering
title(" K-means clustering to find themes (K chosen with silhouette and inertia)")
rows = []
for k in range(3, 11):
    km_ = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    sil = silhouette_score(X, km_.labels_, metric="cosine", sample_size=min(2000, X.shape[0]), random_state=SEED)
    rows.append({"K": k, "inertia": km_.inertia_, "silhouette": sil})
ks = pd.DataFrame(rows)
print(ks.round(4).to_string(index=False))
K = int(ks[ks["K"].between(4, 8)].sort_values("silhouette", ascending=False).iloc[0]["K"])
print(f"Chosen K = {K}: best silhouette among K = 4 to 8 (fewer than 4 clusters is too coarse to be useful as themes). "
      "Silhouette scores for sparse text are always low, so they are used to compare values of K, not as proof of clean groups.")
km = KMeans(n_clusters=K, n_init=10, random_state=SEED).fit(X)
dedup["cluster"] = km.labels_
print("\nCluster sizes:\n", dedup["cluster"].value_counts().sort_index().to_string())
for c in range(K):
    cen = km.cluster_centers_[c]
    terms = [disp(feat[i]) for i in cen.argsort()[::-1][:8]]
    sim = X.dot(cen)
    ex = dedup.iloc[np.argsort(-np.asarray(sim).ravel())[:3]]["title"].tolist()
    print(f"\nCluster {c} ({(dedup['cluster'] == c).mean():.0%} of headlines): {', '.join(terms)}")
    for e in ex:
        print("   -", e[:110])

svd = TruncatedSVD(n_components=2, random_state=SEED).fit_transform(X)
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
ax[0].plot(ks["K"], ks["inertia"], "o-")
ax[0].set_title("Elbow (inertia)")
ax[0].set_xlabel("K")
ax[1].plot(ks["K"], ks["silhouette"], "o-")
ax[1].axvline(K, color="r", ls="--")
ax[1].set_title("Silhouette (cosine)")
ax[1].set_xlabel("K")
sc = ax[2].scatter(svd[:, 0], svd[:, 1], c=dedup["cluster"], cmap="tab10", s=8)
ax[2].set_title("Headlines in 2-D (SVD), coloured by cluster")
ax[2].legend(*sc.legend_elements(), title="cluster", loc="best", fontsize=7)
save_fig("fig14_text_clusters")

fig, ax = plt.subplots(1, K, figsize=(3.2 * K, 3.6), sharex=False)
ax = np.atleast_1d(ax)
for c in range(K):
    cen = km.cluster_centers_[c]
    idx = cen.argsort()[::-1][:8][::-1]
    ax[c].barh([disp(feat[i]) for i in idx], cen[idx])
    ax[c].set_title(f"Cluster {c}", fontsize=9)
    ax[c].tick_params(labelsize=7)
save_fig("fig15_cluster_top_terms")

# link to the structured data (indirect)
title(" Indirect integration: do hazard headlines track heavy-rain days?")
THEMES = {
    "flood": r"flood|inundat|burst bank|overflow",
    "heavy_rain_storm": r"heavy rain|downpour|rainstorm|storm|hailstorm|torrential|lightning",
    "landslide": r"landslide|mudslide",
    "drought_hunger": r"drought|dry spell|famine|hunger|food insecurity",
    "crops_farming": r"crop|farmer|harvest|agricultur|coffee|maize|garden|plant",
    "deaths_displacement": r"kill|dead|death|\bdie|displac|homeless|evacuat|missing|rescue",
    "forecast_warning": r"forecast|warn|meteorolog|\bunma\b|weather",
}
for t_, rx in THEMES.items():
    dedup[f"th_{t_}"] = dedup["clean"].str.contains(rx, regex=True)
print("Headlines per keyword theme (a headline can carry several):")
print(pd.Series({t_: int(dedup[f"th_{t_}"].sum()) for t_ in THEMES}).to_string())
dedup["hazard"] = dedup[["th_flood", "th_heavy_rain_storm", "th_landslide"]].any(axis=1)
print(f"Hazard headlines (flood, heavy rain/storm or landslide): {int(dedup['hazard'].sum())} ({dedup['hazard'].mean():.1%})")
print("\nCluster by theme (share of headlines in the cluster carrying each theme):")
print(dedup.groupby("cluster")[[f"th_{t_}" for t_ in THEMES]].mean().round(2).to_string())

clean_struct = pd.read_csv(f"{ACCESS}_clean.csv", parse_dates=["date"])
clean_struct["month"] = (clean_struct["date"] + pd.Timedelta(days=1)).dt.to_period("M")
rain_m = clean_struct.groupby("month")["heavy_next"].mean().rename("heavy_rate")
dedup["month"] = dedup["date"].dt.to_period("M")
news = dedup.groupby("month").agg(n=("hazard", "size"), hazard=("hazard", "sum"))
news["hazard_share"] = news["hazard"] / news["n"]
m = pd.concat([rain_m, news], axis=1).dropna()
m["cal"] = m.index.month
m["heavy_dev"] = m["heavy_rate"] - m.groupby("cal")["heavy_rate"].transform("mean")
m["news_dev"] = m["hazard_share"] - m.groupby("cal")["hazard_share"].transform("mean")
print(f"\nMonths with both sources: {len(m)}")


def rho(a, b):
    ok = a.notna() & b.notna()
    r, p = stats.spearmanr(a[ok], b[ok])
    return r, p, int(ok.sum())


lag_rows = []
for lab, shift in [("news a month BEFORE the rain (would be predictive)", -1), ("news in the SAME month", 0),
                   ("news a month AFTER the rain (reporting lag)", 1)]:
    s_news = m["hazard_share"].shift(-shift)
    s_dev = m["news_dev"].shift(-shift)
    r1, p1, n1 = rho(m["heavy_rate"], s_news)
    r2, p2, n2 = rho(m["heavy_dev"], s_dev)
    lag_rows.append({"timing": lab, "rho_raw": r1, "p_raw": p1, "rho_deseasonalised": r2, "p_deseason": p2, "n_months": n1})
print(pd.DataFrame(lag_rows).round(3).to_string(index=False))
print("Deseasonalised = each series minus its calendar-month average, so shared seasonality is removed.")
print("Headlines are written after events, so they are context for the model's findings, not same-day predictors "
      "(using them as features would leak the outcome).")

names = {"Mbale": "mbale", "Soroti": "soroti", "Gulu": "gulu", "Arua": "arua", "Pakwach": "pakwach",
         "Fort Portal": "fort portal", "Kasese": "kasese", "Mbarara": "mbarara", "Kabale": "kabale", "Masaka": "masaka"}
d_rate = clean_struct.groupby("district")["heavy_next"].mean()
dm = pd.DataFrame({"headlines_naming_district": {d: int(dedup["clean"].str.contains(n_).sum()) for d, n_ in names.items()},
                   "hazard_headlines": {d: int((dedup["clean"].str.contains(n_) & dedup["hazard"]).sum()) for d, n_ in names.items()},
                   "heavy_day_rate": d_rate})
print("\nDistrict mentions vs heavy-day rate:")
print(dm.round(4).to_string())
r_d, p_d = stats.spearmanr(dm["hazard_headlines"], dm["heavy_day_rate"])
print(f"Spearman across 10 districts: rho = {r_d:.2f}, p = {p_d:.2f} (tiny sample, descriptive only)")

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(m.index.to_timestamp(), m["heavy_rate"], label="Heavy-rain day rate (10 districts)", color="tab:blue")
ax.set_ylabel("Heavy-rain day rate")
ax2 = ax.twinx()
ax2.plot(m.index.to_timestamp(), m["hazard_share"], label="Hazard headline share", color="tab:red", alpha=0.7)
ax2.set_ylabel("Share of headlines about flood / heavy rain / landslide")
ax.set_title("Monthly heavy-rain frequency and hazard headlines")
fig.legend(loc="upper right", bbox_to_anchor=(0.9, 0.88))
save_fig("fig16_news_vs_heavy_rain")

mon = dedup.groupby(["month", "cluster"]).size().unstack(fill_value=0)
(mon.div(mon.sum(axis=1), axis=0)).plot.area(figsize=(12, 4), colormap="tab10")
plt.title("Share of headlines per cluster over time")
save_fig("fig17_cluster_share_over_time")

dedup[["date", "title", "cluster"] + [f"th_{t_}" for t_ in THEMES] + ["hazard"]].to_csv("text_themes.csv", index=False)
with open(f"{ACCESS}_text_model.pkl", "wb") as fh:
    pickle.dump({"tfidf": tfidf, "kmeans": km, "K": K, "themes": THEMES, "stem_to_word": stem_to_word,
                 "stop_words": sorted(STOP), "stemmer": STEMMER}, fh)
print(f"\nSaved text_themes.csv, {ACCESS}_text_model.pkl, figures/.")
