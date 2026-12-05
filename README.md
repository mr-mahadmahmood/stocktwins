# StockTwins: Which companies behave like each other?

Intro to Data Science (DS2001) project. Groups S&P 500 companies by how they behaved
from 2019 to 2025 and checks whether the groups match official industry sectors.

This project does not generate trading signals and is not financial advice.

Live app: https://stocktwins.streamlit.app

## Team
| Member | Roll no. | Role | Part |
|---|---|---|---|
| Muhammad Mahad Mahmood | 24L-2548 | **Group Leader** | Project idea and design, data collection and cleaning, daily returns, accuracy testing and model evaluation, integration |
| Shaheer Ahmed | 25L-2606 | ML Engineer | Co-movement features; logistic regression, SVM, k-NN and gradient boosting; 2025 risk forecast (linear regression); model lab; company explorer |
| Abdullah Tahir | 25L-2549 | Insights Analyst | The 9 behaviour measures, exploratory analysis, standardising, k-means clustering, crash test |

## Models
| Task | Models | Result (5-fold cross-validation) |
|---|---|---|
| Find groups of companies (unsupervised) | k-means on co-movement (market-adjusted daily returns, PCA to 10 patterns), hierarchical clustering, PCA | 11 groups · silhouette 0.25 · match with sectors ARI 0.36 · purity 61.8% (first try on the 9 risk measures, same k: ARI 0.08) |
| Predict a company's sector (classification) | logistic regression, SVM, k-NN, gradient boosting, random forest, k-means classifier | best: logistic regression 91.4% accuracy, F1 91.8% (SVM 88.7%, k-NN 81.8%, boosting 81.3%, random forest 80.7%, k-means 60.8%) |
| Forecast 2025 risk (regression) | linear regression, ridge, random forest regressor | linear regression R² 0.75, MSE 0.0039 (simple "last 6 months" guess: R² 0.58) |

## Dashboard pages
- Overview: headline results, group cards, risk/return, sector and group charts
- Data pipeline: sources, cleaning, and one company traced from prices to its group
- Explore data: distributions, sector comparisons, correlations
- Clusters: 2D/3D PCA map, group profiles, radar and parallel-coordinate charts
- Company explorer: nearest-neighbour "twins" and how a company compares
- Crash test: February-March 2020
- Model evaluation: elbow, silhouette, method comparison, stability
- Model lab: predict a company's sector (logistic regression 91.4%, SVM 88.7%, k-NN 81.8%,
  gradient boosting 81.3%, random forest 80.7%, k-means 60.8%), or assign a k-means group; precision, recall, F1, confusion matrix
- Risk forecast: linear regression forecasts each company's 2025 volatility from 2019-2024 behaviour and recent risk (R² 0.75, MSE 0.0039)
- Data pipeline video: assets/pipeline.mp4

## Run locally

    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements-build.txt
    python build_data.py
    streamlit run app.py

## Data
Prices: Yahoo Finance via `yfinance`. Company and sector list: Wikipedia.

## Limitations
- Results depend on the time window chosen.
- Survivorship bias: today's S&P 500 list excludes companies that failed or left,
  and companies without enough history since 2019 are dropped.
- Today's sector labels are applied to the whole period.
- Extreme values are clipped (winsorized), which softens real outliers.
- Clusters describe the past.
