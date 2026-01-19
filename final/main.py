"""
main.py - FF3 모델 전체 실행 및 통계 분석
==========================================
이 파일은 모든 모듈을 순서대로 실행하고,
회귀분석과 통계 검정을 수행하여 결과를 출력합니다.

실행 방법:
    cd /path/to/FF3/final
    python main.py
"""

import pandas as pd
import numpy as np
from scipy import stats
import statsmodels.api as sm
import warnings
import os

warnings.filterwarnings('ignore')

# ============================================================
# 다른 모듈 import
# 
# [왜 필요한가?]
# 앞에서 만든 파일들의 함수를 가져와서 사용합니다.
# 코드를 분리했기 때문에 각 역할이 명확해집니다.
# ============================================================
# ============================================================
# 아래 import는 run_full_analysis() 함수 안에서 수행합니다.
# 파일명에 숫자가 있어서 직접 import가 어렵기 때문입니다.
# ============================================================


# ============================================================
# 설정값 (사용자가 변경 가능)
# ============================================================

# 데이터 경로
STOCK_DATA_PATH = "../krx_data_final/combined/ALL_STOCKS_HISTORY.parquet"
KOSPI_DATA_PATH = "../krx_data_final/index/KOSPI200.csv"

# 필터링 기준
MIN_PRICE = 1000              # 최소 주가 (원)
BOTTOM_PERCENTILE = 30        # 제외할 시가총액 하위 %

# 무위험 수익률 (연율)
# 0 = 초과수익률 대신 수익률 자체 사용
# 0.02 = 연 2% 무위험 수익률
RF_ANNUAL = 0.0

# 결과 저장 폴더
OUTPUT_DIR = "results"


def analyze_factor_statistics(factors):
    """
    각 팩터의 통계량을 분석합니다.
    
    [왜 이 함수가 필요한가?]
    팩터가 통계적으로 유의미한지 검정해야 합니다.
    평균이 0과 유의하게 다른지 t-test로 확인합니다.
    
    출력하는 통계량:
    - 평균 (일별, 연율화)
    - 표준편차 (일별, 연율화)
    - t-value: 평균이 0과 얼마나 다른지
    - p-value: t-value의 유의성 (0.05 미만이면 유의)
    - Sharpe Ratio: 위험 대비 수익률
    
    Parameters
    ----------
    factors : DataFrame
        모든 팩터가 포함된 데이터프레임
    
    Returns
    -------
    DataFrame
        팩터별 통계량
    """
    
    print("\n" + "="*70)
    print("📊 FACTOR STATISTICS (팩터 통계)")
    print("="*70)
    
    results = {}
    
    for factor in ['MKT', 'SMB', 'HML']:
        data = factors[factor].dropna()
        
        # ============================================================
        # 기본 통계량 계산
        # ============================================================
        n = len(data)
        mean_daily = data.mean()
        std_daily = data.std()
        
        # 연율화: 일별 × 252일 (평균), × √252 (표준편차)
        mean_annual = mean_daily * 252
        std_annual = std_daily * np.sqrt(252)
        
        # ============================================================
        # t-test
        # 
        # [왜 필요한가?]
        # 팩터 평균이 0과 유의하게 다른지 검정합니다.
        # 귀무가설(H0): 팩터 평균 = 0
        # p-value < 0.05면 귀무가설 기각 → 팩터가 유의미함
        # ============================================================
        t_stat, p_value = stats.ttest_1samp(data, 0)
        
        # Sharpe Ratio = 평균 / 표준편차 (연율화)
        sharpe = mean_annual / std_annual if std_annual != 0 else np.nan
        
        results[factor] = {
            'N (거래일)': n,
            '일평균 (%)': f'{mean_daily*100:.4f}',
            '일표준편차 (%)': f'{std_daily*100:.4f}',
            '연환산 평균 (%)': f'{mean_annual*100:.2f}',
            '연환산 표준편차 (%)': f'{std_annual*100:.2f}',
            't-value': f'{t_stat:.3f}',
            'p-value': f'{p_value:.4f}',
            'Sharpe Ratio': f'{sharpe:.3f}',
            '유의성 (5%)': '✓' if p_value < 0.05 else '✗'
        }
    
    result_df = pd.DataFrame(results).T
    
    print(result_df.to_string())
    print("\n※ 유의성: p-value < 0.05이면 ✓ (팩터가 0과 유의하게 다름)")
    
    return result_df


def analyze_factor_correlations(factors):
    """
    팩터 간 상관관계를 분석합니다.
    
    [왜 이 함수가 필요한가?]
    팩터들이 너무 높은 상관관계를 가지면 다중공선성 문제가 생깁니다.
    회귀분석 결과의 신뢰성을 위해 확인이 필요합니다.
    
    Parameters
    ----------
    factors : DataFrame
        팩터 데이터
    """
    
    print("\n" + "="*70)
    print("📊 FACTOR CORRELATIONS (팩터 상관관계)")
    print("="*70)
    
    corr_matrix = factors[['MKT', 'SMB', 'HML']].corr()
    print(corr_matrix.round(4).to_string())
    print("\n※ 상관계수가 0.7 이상이면 다중공선성 우려")


def run_ff3_regression(portfolio_returns, factors):
    """
    각 포트폴리오에 대해 FF3 회귀분석을 수행합니다.
    
    [왜 이 함수가 필요한가?]
    포트폴리오의 수익률이 FF3 팩터로 얼마나 설명되는지 분석합니다.
    
    회귀식:
    R_i - R_f = α + β_MKT × MKT + β_SMB × SMB + β_HML × HML + ε
    
    - α (Alpha): 팩터로 설명되지 않는 초과수익
    - β: 각 팩터에 대한 민감도
    
    Parameters
    ----------
    portfolio_returns : DataFrame
        포트폴리오별 수익률
    factors : DataFrame
        팩터 데이터
    
    Returns
    -------
    DataFrame
        회귀분석 결과
    """
    
    print("\n" + "="*70)
    print("📊 FF3 REGRESSION RESULTS (회귀분석 결과)")
    print("="*70)
    
    results = []
    portfolios = portfolio_returns['Portfolio'].unique()
    
    for portfolio in sorted(portfolios):
        
        # 해당 포트폴리오 수익률 추출
        port_data = portfolio_returns[
            portfolio_returns['Portfolio'] == portfolio
        ][['Date', 'Return']].copy()
        
        # 팩터 데이터와 병합
        merged = pd.merge(port_data, factors, on='Date', how='inner')
        
        # ============================================================
        # 초과수익률 계산
        # 
        # 포트폴리오 수익률 - 무위험 수익률
        # RF_Daily가 factors에 있으므로 그걸 사용
        # ============================================================
        merged['Excess_Return'] = merged['Return'] - merged['RF_Daily']
        
        # ============================================================
        # 회귀분석 실행
        # 
        # OLS (Ordinary Least Squares): 최소자승법
        # y = 종속변수 (설명하려는 것) = 초과수익률
        # X = 독립변수 (설명하는 것) = MKT, SMB, HML
        # 
        # add_constant: 상수항(α)을 추가
        # ============================================================
        y = merged['Excess_Return']
        X = merged[['MKT', 'SMB', 'HML']]
        X = sm.add_constant(X)
        
        model = sm.OLS(y, X).fit()
        
        # ============================================================
        # 결과 추출
        # 
        # params: 계수 값 (α, β들)
        # tvalues: t-value (계수가 0과 유의하게 다른지)
        # pvalues: p-value (t-value의 유의성)
        # rsquared: R² (설명력)
        # ============================================================
        results.append({
            'Portfolio': portfolio,
            'Alpha (%)': model.params['const'] * 100,
            'Alpha t': model.tvalues['const'],
            'Alpha p': model.pvalues['const'],
            'MKT β': model.params['MKT'],
            'MKT t': model.tvalues['MKT'],
            'MKT p': model.pvalues['MKT'],
            'SMB β': model.params['SMB'],
            'SMB t': model.tvalues['SMB'],
            'SMB p': model.pvalues['SMB'],
            'HML β': model.params['HML'],
            'HML t': model.tvalues['HML'],
            'HML p': model.pvalues['HML'],
            'R²': model.rsquared,
            'Adj R²': model.rsquared_adj,
            'F-stat': model.fvalue,
            'F p-value': model.f_pvalue,
            'N': len(y)
        })
    
    result_df = pd.DataFrame(results)
    
    # 가독성 좋게 출력
    print("\n[계수 및 유의성]")
    display_cols = ['Portfolio', 'Alpha (%)', 'Alpha t', 'Alpha p', 
                    'MKT β', 'SMB β', 'HML β', 'R²']
    print(result_df[display_cols].round(4).to_string(index=False))
    
    print("\n[설명]")
    print("- Alpha (%): 일별 초과수익률 (연율화하려면 ×252)")
    print("- β: 팩터에 대한 민감도 (1이면 시장과 동일하게 움직임)")
    print("- t: t-value (|t| > 2이면 대략 유의)")
    print("- p: p-value (< 0.05이면 유의)")
    print("- R²: 설명력 (1에 가까울수록 좋음)")
    
    return result_df


def save_all_results(factors, factor_stats, regression_results, 
                     portfolio_returns, output_dir):
    """
    모든 결과를 CSV 파일로 저장합니다.
    
    [왜 이 함수가 필요한가?]
    결과를 파일로 저장해야 나중에 다시 볼 수 있습니다.
    Excel이나 다른 프로그램에서 분석할 수도 있습니다.
    
    Parameters
    ----------
    factors : DataFrame
        팩터 데이터
    factor_stats : DataFrame
        팩터 통계량
    regression_results : DataFrame
        회귀분석 결과
    portfolio_returns : DataFrame
        포트폴리오 수익률
    output_dir : str
        저장할 폴더
    """
    
    print("\n" + "="*70)
    print("💾 SAVING RESULTS (결과 저장)")
    print("="*70)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 저장
    factors.to_csv(f'{output_dir}/ff3_factors.csv', index=False)
    factor_stats.to_csv(f'{output_dir}/factor_statistics.csv')
    regression_results.to_csv(f'{output_dir}/regression_results.csv', index=False)
    portfolio_returns.to_csv(f'{output_dir}/portfolio_returns.csv', index=False)
    
    print(f"저장 위치: {os.path.abspath(output_dir)}")
    print(f"  - ff3_factors.csv (일별 팩터 값)")
    print(f"  - factor_statistics.csv (팩터 통계)")
    print(f"  - regression_results.csv (회귀분석 결과)")
    print(f"  - portfolio_returns.csv (포트폴리오 수익률)")
    print("\n✅ 모든 결과 저장 완료!")


def run_full_analysis():
    """
    전체 FF3 분석을 실행합니다.
    
    [왜 이 함수가 필요한가?]
    모든 단계를 순서대로 실행하는 메인 함수입니다.
    이 함수 하나만 호출하면 전체 분석이 완료됩니다.
    """
    
    print("\n" + "="*70)
    print("🚀 FAMA-FRENCH 3-FACTOR MODEL ANALYSIS")
    print("   한국 주식시장 실증 분석")
    print("="*70)
    
    # ============================================================
    # 모듈 import (동적 import 사용)
    # 
    # [왜 이렇게 하는가?]
    # 파일명이 '1_data_loader.py'처럼 숫자로 시작하면
    # from 1_data_loader import ... 형태로 import가 안 됩니다.
    # 그래서 importlib을 사용해 동적으로 import합니다.
    # ============================================================
    import importlib.util
    import sys
    
    def import_module(file_name, module_name):
        """파일에서 모듈을 동적으로 import합니다."""
        spec = importlib.util.spec_from_file_location(module_name, file_name)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module
    
    # 각 모듈 import
    data_loader = import_module("1_data_loader.py", "data_loader")
    data_cleaner = import_module("2_data_cleaner.py", "data_cleaner")
    portfolio_builder = import_module("3_portfolio_builder.py", "portfolio_builder")
    return_calculator = import_module("4_return_calculator.py", "return_calculator")
    factor_calculator = import_module("5_factor_calculator.py", "factor_calculator")
    
    # ============================================================
    # 1단계: 데이터 로드
    # ============================================================
    print("\n" + "="*70)
    print("STEP 1: 데이터 로드")
    print("="*70)
    
    stock_df = data_loader.load_stock_data(STOCK_DATA_PATH)
    kospi_df = data_loader.load_kospi200_data(KOSPI_DATA_PATH)
    data_loader.print_data_summary(stock_df, kospi_df)
    
    # ============================================================
    # 2단계: 데이터 정리
    # ============================================================
    clean_df = data_cleaner.clean_all_data(stock_df, MIN_PRICE, BOTTOM_PERCENTILE)
    
    # ============================================================
    # 3단계: 포트폴리오 분류
    # ============================================================
    portfolio_df = portfolio_builder.build_portfolios(clean_df)
    
    # ============================================================
    # 4단계: 수익률 계산
    # ============================================================
    portfolio_returns = return_calculator.calculate_all_returns(stock_df, portfolio_df)
    
    # ============================================================
    # 5단계: 팩터 계산
    # ============================================================
    factor_calculator.set_risk_free_rate(RF_ANNUAL)
    factors = factor_calculator.calculate_all_factors(portfolio_returns, kospi_df)
    
    # ============================================================
    # 6단계: 통계 분석
    # ============================================================
    factor_stats = analyze_factor_statistics(factors)
    analyze_factor_correlations(factors)
    
    # ============================================================
    # 7단계: 회귀분석
    # ============================================================
    regression_results = run_ff3_regression(portfolio_returns, factors)
    
    # ============================================================
    # 8단계: 결과 저장
    # ============================================================
    save_all_results(factors, factor_stats, regression_results, 
                     portfolio_returns, OUTPUT_DIR)
    
    # ============================================================
    # 최종 요약
    # ============================================================
    print("\n" + "="*70)
    print("🎉 ANALYSIS COMPLETE!")
    print("="*70)
    print(f"\n📊 분석 기간: {factors['Date'].min().date()} ~ {factors['Date'].max().date()}")
    print(f"📊 분석 일수: {len(factors):,}일")
    print(f"📊 포트폴리오: 6개 (2×3)")
    print(f"📊 팩터: MKT, SMB, HML")
    print(f"\n결과 파일: {os.path.abspath(OUTPUT_DIR)}/")
    
    return factors, factor_stats, regression_results


# ============================================================
# 실행
# ============================================================
if __name__ == "__main__":
    
    factors, stats, regression = run_full_analysis()
