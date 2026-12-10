# Forecasting Next-Day Heavy-Rain Days for District Agricultural Early Warning in Uganda



**Course:** DSC8203 Data Science Lifecycle, MSc Data Science (MSDS), Year 1 Semester 1.
**Group C:** Magala Muhusinu (B40820) and Mbuya Christine Fridah (B36111)
**Stakeholder:** District Agricultural Officer
**Problem:** Given today's weather, predict whether tomorrow will be a heavy-rain day (20 mm or more) in a district, so the officer can issue early warnings on planting, harvesting, drainage and produce protection.
**SDG alignment:** SDG 13 (target 13.1) and SDG 2 (target 2.4); Uganda's Fourth National Development Plan (NDP IV, 2025/26 to 2029/30).



## Key results

|Model (test set, 4,590 district-days, 135 heavy days)|ROC-AUC|PR-AUC|Brier|
|-|-|-|-|
|Seasonal climatology (baseline)|0.612|0.039|0.0285|
|Persistence: heavy today (baseline)|0.584|0.061|0.0475|
|**Statistical model: logistic regression, log rainfall (recommended)**|**0.819**|0.170|0.0264|
|ML: penalised logistic regression|0.815|0.189|0.0262|
|ML: random forest|0.818|0.169|0.0264|
|ML: gradient boosting|0.818|0.168|0.0265|

The ML models matched but did not significantly beat the statistical model (paired block bootstrap, all intervals include zero), so the statistical model is recommended for its interpretability and low maintenance cost.



## Repository contents

|File|Purpose|
|-|-|
|`collect\\\_data.py`|Collects daily weather for 10 districts (NASA POWER and Open-Meteo ERA5), checks grid cells and merges, writes `B40820\\\_B36111\\\_raw.csv`|
|`collect\\\_text.py`|Collects news headline metadata (Google News RSS, monthly windows); writes `B40820\\\_B36111\\\_text.csv`|
|`clean\\\_data.py`|Validity checks, feature engineering; writes `B40820\\\_B36111\\\_clean.csv`|
|`eda\\\_tests.py`|Exploratory analysis and hypothesis tests (H1 to H3); writes figures|
|`stat\\\_model.py`|Baselines, logistic regression, diagnostics, leakage checks, sensitivity, uncertainty; writes `B40820\\\_B36111\\\_Stat\\\_model.pkl`, `split\\\_info.json`, `test\\\_predictions.csv`|
|`ml\\\_model.py`|Three ML models, feature selection, tuning, ablation, final comparison; writes `B40820\\\_B36111\\\_ML\\\_model.pkl`, `B40820\\\_B36111\\\_recommended\\\_model.pkl`|
|`nlp\\\_text.py`|Text preprocessing, TF-IDF, K-means themes, indirect link to rainfall|
|`app.py`|Streamlit prototype (inputs, prediction, recommendation panel)|
|`Part\\\_A\\\_Framing\\\_Data\\\_EDA.ipynb`, `Part\\\_B\\\_Statistical\\\_and\\\_ML\\\_Modelling.ipynb`, `Part\\\_C\\\_NLP\\\_and\\\_Decision\\\_Support.ipynb`|Executed notebooks (problem framing, cleaning, EDA; statistical and ML modelling; NLP and decision support), each with a markdown explanation after every activity|
|`figures/`|Charts produced by the scripts|
|`requirements.txt`|Python dependencies|

## 

## Setup

**Software environment:** Windows 11, Python 3.12.10. Package versions: pandas 2.2.2, numpy 2.1.1, scipy 1.14.1, scikit-learn 1.7.2, statsmodels 0.15.0, matplotlib 3.9.2, nltk 3.10.4, streamlit 1.68.0.
python -m pip install -r requirements.txt
```

**Windows note:** if installing Streamlit fails with "filename or extension is too long" (Microsoft Store Python), use a short virtual environment:

```
python -m venv C:\\\\st
C:\\\\st\\\\Scripts\\\\python -m pip install streamlit pandas numpy
C:\\\\st\\\\Scripts\\\\python -m streamlit run app.py
```

## How to reproduce (please run from the repository folder, in this order)

```
python collect\\\_data.py        # about 5 minutes, needs internet
python collect\\\_text.py        # about 4 minutes, needs internet
python clean\\\_data.py
python eda\\\_tests.py           # writes fig1 to fig6
python stat\\\_model.py > stat\\\_log.txt
python ml\\\_model.py > ml\\\_log.txt        # about 10 to 30 minutes
python nlp\\\_text.py > nlp\\\_log.txt
streamlit run app.py
```

**Notebooks**

```
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 Part\\\_A\\\_Framing\\\_Data\\\_EDA.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 Part\\\_B\\\_Statistical\\\_and\\\_ML\\\_Modelling.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 Part\\\_C\\\_NLP\\\_and\\\_Decision\\\_Support.ipynb
```



## Random seeds and splits

* Random seed **42** in every script (NumPy, scikit-learn, K-means, bootstrap).
* **Time-based split** (never random): training 2019-01-07 to 2024-09-26 (20,900 rows), test 2024-09-28 to 2025-12-30 (4,590 rows), one day dropped between them. The exact dates are stored in `split\\\_info.json` and reused by `ml\\\_model.py`, so every model is scored on the same test rows.
* Decision thresholds are chosen on a validation block inside the training data only. Hyperparameter search uses `TimeSeriesSplit` (5 expanding folds, 2-day gap) on training data only.

## 

## Data sources and collection dates

|Data|Source|Collected|Notes|
|-|-|-|-|
|Daily weather, 10 districts, 2019 to 2025|NASA POWER daily point API (https://power.larc.nasa.gov/)|30 Nov 2026|Open data; gridded reanalysis, not gauge readings|
|Second rainfall series|Open-Meteo historical archive, ERA5-based (https://open-meteo.com/)|30 Nov 2026|Open data; used for sensitivity analysis|
|News headlines (3,506 collected, 3,494 after de-duplication)|Google News RSS, monthly windows, 2019 to 2025|9 Dec 2026|Title, link, date and outlet only; no article text stored|





## Data protection, licensing and ethics

* No personal data are used. No API keys, passwords or credentials are required or stored.
* Weather data come from open services. Headlines are stored as metadata only, for non-commercial coursework, and the headline file is **not published in this repository** (it is excluded by `.gitignore` and was submitted privately on Moodle). Check each source's current terms before reuse.
* The model predicts a gridded, modelled rainfall product, not field observations. Alerts should be confirmed with local gauges or forecasts. The green tier does not mean safe: about 45% of heavy-rain days arrive without an amber or red alert.

## 

## Limitations

Gridded and modelled rainfall (the two sources correlate at only 0.25); rare events (about 3.7% of district-days); ten selected districts; unobserved local storms, river flows and climate drivers; a news corpus dominated by general farming stories; a lower heavy-day rate in the test period than in training.

## 

## Contributions

|Member|Contribution|
|-|-|
|Magala Muhusinu (B40820)|Part A: problem framing, hypotheses and SDG/NDP alignment; weather data collection script and privacy/licensing documentation; data cleaning and feature engineering.<br /> <br />Part B: statistical model (model family, interaction term, interpretation, diagnostics, test-set evaluation); ablation study; final model comparison and recommendation. <br /><br />Part C: text preprocessing and TF-IDF; Streamlit app; report sections 1 to 3 and IEEE references; GitHub repository setup; slides 1 to 7.|
|Mbuya Christine Fridah (B36111)|Part A: news text collection and de-identification; exploratory data analysis, hypothesis tests and five key insights. <br /><br />Part B: leakage and validation design; sensitivity analysis and uncertainty; ML model training and feature selection; hyperparameter optimisation; deployment reflection. <br /><br />Part C: K-means clustering; link of text results to Parts A and B; stakeholder recommendations and monitoring plan; report sections 4 to 5, ethics, limitations and conclusion; README and documentation; slides 8 to 13.|





