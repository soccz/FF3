# 📊 Korean Market Fama-French 3-Factor Model (FF3)

> **Quantitative Analysis of KOSPI & KOSDAQ using the Fama-French 3-Factor Model**

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

This project provides a comprehensive toolkit for analyzing the Korean stock market (KOSPI/KOSDAQ) using the **Fama-French 3-Factor Model**. It includes automated data collection from KRX, factor construction (SMB, HML), and regression analysis to evaluate portfolio performance.

---

## 🚀 Key Features

*   **📈 Automated Data Collection**:
    *   Scrapes daily OHLCV (Open, High, Low, Close, Volume) and fundamental data (BPS, PBR, Market Cap) for **all** listed Korean stocks from 1995 to present.
    *   Handles "Survivor Bias" by including delisted stocks.
    *   Uses `multiprocessing` for high-speed data fetching.

*   **🧮 Factor Construction**:
    *   **Mkt-RF (Market Excess Return)**: KOSPI returns minus Risk-Free Rate.
    *   **SMB (Small Minus Big)**: Size factor (Small Cap vs. Large Cap).
    *   **HML (High Minus Low)**: Value factor (High B/M vs. Low B/M).
    *   Implements the standard 2x3 portfolio sort methodology.

*   **🔍 Regression Analysis**:
    *   Calculates Alpha (excess return) and Beta coefficients for each factor.
    *   Provides t-statistics and p-values to assess statistical significance.

*   **📊 Visualization**:
    *   Time-series plots of cumulative returns for factors (SMB, HML, Mkt-RF).
    *   Correlation heatmaps between factors.

---

## 🛠️ Project Architecture

```mermaid
graph TD
    A[KRX Data Collection] -->|krx_data.py| B(Raw Data Store)
    B -->|ff3_factor_builder.py| C{Factor Construction}
    C -->|Calculate SMB, HML| D[FF3 Factors CSV]
    D -->|ff3_regression.py| E[Regression Analysis]
    D -->|ff3_visualization.py| F[Visualization]
    E --> G[Model Alpha & Betas]
```

## 📂 Directory Structure

```bash
FF3/
├── krx_data.py            # Main data collection script (KRX scraper)
├── ff3_factor_builder.py  # Constructs SMB, HML factors from raw data
├── ff3_regression.py      # Performs OLS regression on portfolios/stocks
├── ff3_visualization.py   # Visualizes factor returns and correlations
├── ff3_factors/           # 💾 Output: Calculated Daily Factors
│   └── ff3_factors_korea.csv
├── ff3_results/           # 📊 Output: Regression Results & Plots
└── test/                  # Unit tests for model implementations
```

---

## ⚡ Quick Start

### 1. Prerequisites

Ensure you have Python installed. Install dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn pykrx tqdm
```

### 2. Data Collection

Fetch the latest historical data from KRX. **Note:** This process may take time as it downloads ~30 years of daily data for all stocks.

```bash
python krx_data.py
```
*   Data will be saved in `krx_data_final/`.

### 3. Build Factors

Generate the Fama-French 3 factors based on the collected data.

```bash
python ff3_factor_builder.py
```
*   Output saved to `ff3_factors/ff3_factors_korea.csv`.

### 4. Run Analysis

Run regression analysis or visualize the factors.

```bash
# Run Regression
python ff3_regression.py

# Generate Plots
python ff3_visualization.py
```

---

## 📝 Reference

*   **Fama, E. F., & French, K. R. (1993).** Common risk factors in the returns on stocks and bonds. *Journal of Financial Economics*.
*   Data source: [KRX Information Data System](http://data.krx.co.kr/) via `pykrx`.

## ⚠️ Disclaimer

This project is for educational and research purposes only. The constructed factors and analysis results should not be used as the sole basis for investment decisions.
