# FF3 (Fama-French 3-Factor Model) Project

This project implements the Fama-French 3-Factor Model analysis for Korean stocks (KOSPI/KOSDAQ).

## Project Structure

- **Core Scripts**:
  - `ff3_factor_builder.py`: Constructs the SMB and HML factors.
  - `ff3_regression.py`: Performs regression analysis using the factors.
  - `ff3_visualization.py`: Visualizes the results.
  - `krx_data.py` / `krx_data_retry.py`: Scripts for collecting data from KRX.

- **Data Directories**:
  - `krx_data_final/`: Contains collected stock data.
  - `ff3_factors/`: Stores calculated factors.
  - `ff3_results/`: Stores regression results.

- **Testing**:
  - `test/`: Contains model implementation tests (`ff3_model.py`, `ff5_model.py`, `capm_model.py`).

## Usages

1. **Data Collection**: Run `krx_data.py` to fetch stock data.
2. **Factor Building**: Run `ff3_factor_builder.py` to generate Fama-French factors.
3. **Regression**: Run `ff3_regression.py` to analyze stock performance against factors.
