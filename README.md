# Real-Estate-Investment-Case

A Python pipeline that forecasts sovereign **debt-to-GDP for all 38 OECD countries through 2028** and turns those forecasts into a ranked real-estate allocation recommendation. Built with `pandas` and `scikit-learn`: it merges 18 macro-financial indicators into a clean country-year panel, fits a Ridge regression with country fixed effects (validated out-of-sample on the COVID years), projects each feature forward, and blends the debt forecast with five demand drivers into a single composite score. Charts are produced with `matplotlib`.

The premise: sovereign debt drives interest rates and growth, which in turn drive property values and rental demand. A country with a stable, low debt trajectory *and* strong demand fundamentals is the better place to allocate capital — so the project forecasts the first and scores it against the second.

The work is split across two notebooks: one builds the dataset, the other models it.

## Repository layout

```
Real-Estate-Investment-Case/
├── code/
│   ├── RealEstateCase_DataPrep.ipynb        # load → merge → clean → export master dataset
│   └── RealEstateCase_DataModelling.ipynb   # features → model → forecast → score → charts
├── data/                                     # 21 raw source files + generated master dataset
└── README.md
```

## Data

The target variable is central-government debt-to-GDP; 17 supplemental indicators cover growth, trade, fiscal position, and demographics. Coverage is 38 OECD countries × 2010–2023 (532 country-year observations). Sources:

| Domain | Indicators | Source |
|--------|-----------|--------|
| Debt & fiscal | Debt-to-GDP, general-government debt & expenditure | IMF Global Debt Database, IMF WEO / Fiscal Monitor |
| Government | Expenditure, tax revenue, social spending | UNCTAD, OECD Global Revenue Statistics, OECD SOCX |
| Growth & trade | GDP, inflation, exports, imports, FDI | World Bank WDI |
| Demographics & labour | Population growth, urbanisation, net migration, working-age share, labour-force participation, unemployment | World Bank WDI |

**Missing-data rule: no imputation.** Gaps are closed only by merging in a consistently defined real source — IMF general-government series for debt and expenditure, OECD SOCX for social spending. Tax revenue was replaced wholesale with OECD Revenue Statistics rather than patched, because the World Bank series is defined inconsistently across countries. The one exception is six `social_spending` cells with no published figure anywhere, carried from the adjacent year and flagged in the notebook. Rows still missing any model feature are dropped; all 38 countries are retained.

## Methodology

**Feature engineering.** Two variables are derived that aren't in the raw data: annual GDP growth (computed using the 2009 GDP level so that 2010 is a valid observation, not a dropped baseline) and trade openness (exports + imports as a share of GDP). The model uses 13 features:

`gdp_growth`, `inflation`, `unemployment`, `gov_expenditure`, `tax_revenue`, `trade_openness`, `pop_growth`, `urban_pop`, `fdi`, `labor_force_part`, `social_spending`, `net_migration`, `pop_15_64` — plus one dummy per country.

**Model.** A Ridge regression with country fixed effects:

```
debt_to_gdp = β·X + country_dummies + ε
```

The country dummies (`pd.get_dummies(..., drop_first=True)`) absorb time-invariant national factors — institutions, legal system, fiscal culture — that shift the debt level but aren't in the feature set, so the coefficients on `X` measure within-country relationships rather than cross-country confounds. Features are standardised (fit on the training split only), and Ridge's L2 penalty handles the multicollinearity that country panels and correlated macro series introduce. Ridge is benchmarked against Random Forest, Gradient Boosting, and a naïve mean predictor.

**Validation.** A time-based split, not random: train on 2010–2019, test on 2020–2023. The test window deliberately contains the COVID shock, so the reported accuracy is genuine out-of-sample forecasting performance under stress. For the actual 2024–2028 forecast, the selected model is refit on the full 2010–2023 history, and the 95% confidence band comes from the full-sample residuals.

**Forecast.** Each feature is extrapolated per country with a linear trend fit on 2015–2023, fed through the refit model, and bounded by ±1.96σ intervals.

## Model results

Tested on the unseen 2020–2023 window:

| Model | MAPE | R² | Adj. R² |
|-------|------|-----|---------|
| **Ridge + country FE** (selected) | **18.6%** | **0.925** | **0.887** |
| Gradient Boosting | 25.6% | 0.843 | 0.765 |
| Random Forest | 34.4% | 0.808 | 0.714 |
| Naïve mean (baseline) | 61.6% | −0.02 | −0.53 |

Ridge explains 92.5% of out-of-sample variance and forecasts the average country-year to within ~19% of the true ratio — a 3.3× improvement on the naïve baseline, which does worse than guessing the sample mean. The standardised coefficients behave as theory predicts: higher GDP growth and tax revenue pull debt down; higher government expenditure and unemployment push it up. Refitting on full history gives a ±14.8-point 95% band on each 2028 forecast — comfortably tighter than the tens-of-points gaps that separate countries in the ranking.

## Investment scoring

A debt forecast alone isn't an allocation thesis, so the forecast is combined with five demand drivers. Each dimension is normalised 0–1 across the 38-country peer set (best = 1) and weighted:

| Dimension | Weight | Direction |
|-----------|--------|-----------|
| Predicted 2028 debt-to-GDP | 30% | lower better |
| Avg GDP growth (2019–23) | 25% | higher better |
| FDI / GDP (2019–23) | 20% | higher better |
| Population growth (2019–23) | 10% | higher better |
| Urbanisation | 8% | higher better |
| Unemployment (2019–23) | 7% | lower better |

Weights are exposed as sliders in the notebook, so the ranking can be re-weighted and re-run interactively. Every country is scored on the same axes and ranked — none is pre-selected.

**Output:** Luxembourg ranks #1 of 38 (composite 0.82; #2 Estonia 0.75), combining a low, stable forecast debt path (~28.6% in 2028) with top-tier FDI and demographics. It wins on the *balance* of debt safety and demand, not on any single metric — its headline GDP growth is only middling (20th of 38) — which is the point of a weighted score. The pick holds under all three macro scenarios (recession, base, strong growth), staying far below the 80% sovereign-risk threshold in each.

## Running it

```bash
pip install pandas numpy scikit-learn matplotlib openpyxl
```

Run **Data Prep first** (it writes `master_dataset_VJackson.csv` into `data/`), then **Data Modelling**. Both notebooks read from `../data/`, so they expect to run from the `code/` folder with the raw files present in `data/`.

To run in Colab, open a notebook from the GitHub tab and add a cell at the top:

```python
!git clone https://github.com/jacksonarmitage21-wq/Real-Estate-Investment-Case.git
%cd Real-Estate-Investment-Case/code
```

then Runtime → Run all.

## Caveats

Coursework project (AFM 244, University of Waterloo). Not investment advice. Two limitations worth naming: the forecast assumes each feature's recent linear trend persists for five years, which understates turning points; and the analysis is entirely country-level macro data — there's no property-level pricing, so it identifies attractive *markets*, not assets. The recommended market is also small and relatively illiquid, which the scoring rewards on fundamentals but doesn't penalise for capacity. Results come from the model run on the sources listed above.
