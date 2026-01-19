# -*- coding: utf-8 -*-
"""
================================================================================
Fama-French 3-Factor Regression Analysis (FF3 회귀분석)
================================================================================

📚 이론적 배경: 왜 회귀분석을 하는가?
================================================================================

1. FF3 회귀모형
   -------------
   
   R_i - R_f = α + β_MKT(MKT-RF) + β_SMB(SMB) + β_HML(HML) + ε
   
   각 계수의 의미:
   
   [α (Alpha, 알파)]
   - 3개 팩터로 설명되지 않는 "초과수익률"
   - α > 0: 팩터 대비 우수한 성과 (Skill or Anomaly)
   - α = 0: 팩터에 의해 완전히 설명됨
   - α < 0: 팩터 대비 부진한 성과
   
   실무적 의미:
   - 펀드매니저 성과 평가: "이 펀드의 수익률은 운인가, 실력인가?"
   - α가 유의하게 양수면 -> 실력이 있다고 해석
   
   -------------------------------------------------------------------
   
   [β_MKT (Market Beta, 시장 베타)]
   - 시장 초과수익률에 대한 민감도
   - β_MKT = 1.0: 시장과 동일하게 움직임
   - β_MKT > 1.0: 시장보다 더 변동적 (공격적 포트폴리오)
   - β_MKT < 1.0: 시장보다 덜 변동적 (방어적 포트폴리오)
   
   CAPM의 베타와 동일하지만, FF3에서는 추가 팩터를 통제한 상태
   -> "순수한" 시장 민감도
   
   -------------------------------------------------------------------
   
   [β_SMB (Size Beta, 사이즈 베타)]
   - SMB 팩터에 대한 민감도 = Size Exposure
   - β_SMB > 0: 소형주 성격 (Small Tilt)
   - β_SMB < 0: 대형주 성격 (Large Tilt)
   - β_SMB = 0: Size 중립
   
   해석 예시:
   - β_SMB = 0.5: SMB가 1% 오르면 이 주식은 추가로 0.5% 상승
   - 소형주 펀드는 β_SMB가 높을 것으로 예상
   
   -------------------------------------------------------------------
   
   [β_HML (Value Beta, 가치 베타)]
   - HML 팩터에 대한 민감도 = Value Exposure
   - β_HML > 0: 가치주 성격 (Value Tilt)
   - β_HML < 0: 성장주 성격 (Growth Tilt)
   - β_HML = 0: Style 중립
   
   해석 예시:
   - β_HML = 0.8: HML이 1% 오르면 이 주식은 추가로 0.8% 상승
   - 가치주 펀드는 β_HML이 높을 것으로 예상


2. 회귀분석의 활용
   ---------------
   
   [펀드/포트폴리오 성과 평가]
   - 펀드 수익률을 FF3로 분해
   - α가 유의하게 양수인가? -> 펀드매니저 실력 평가
   - β들의 값 -> 펀드의 스타일 분석 (소형 vs 대형, 가치 vs 성장)
   
   [개별 주식 특성 분석]
   - 특정 종목의 팩터 노출도 측정
   - 예: 삼성전자는 β_SMB < 0 (대형주), β_HML ≈ 0 (중립)
   
   [기대수익률 추정]
   - FF3 모형을 통한 자본비용(Cost of Capital) 추정
   - E[R_i] = R_f + β_MKT × E[MKT-RF] + β_SMB × E[SMB] + β_HML × E[HML]


3. 회귀분석 결과 해석
   ------------------
   
   [t-statistic과 p-value]
   - 해당 계수가 0과 유의하게 다른가?
   - |t| > 1.96 (또는 p < 0.05) -> 5% 수준에서 유의
   
   [R² (결정계수)]
   - 모형이 수익률 변동의 몇 %를 설명하는가?
   - FF3는 일반적으로 R² = 70~95% (개별 종목 기준)
   - CAPM보다 10~20%p 높음
   
   [Adjusted R²]
   - 변수 수를 고려한 조정된 R²
   - 변수 추가로 인한 과적합 방지

================================================================================
"""

import os
import pandas as pd
import numpy as np
import statsmodels.api as sm
from glob import glob
from datetime import datetime
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


# ==========================================
# [설정]
# ==========================================
BASE_DIR = "./krx_data_final"
STOCK_DIR = os.path.join(BASE_DIR, "stock")
FACTOR_DIR = "./ff3_factors"
OUTPUT_DIR = "./ff3_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# [함수] 팩터 데이터 로딩
# ==========================================

def load_ff3_factors(factor_file="ff3_factors_korea.csv"):
    """
    📊 FF3 팩터 데이터 로딩
    
    필요한 컬럼:
    - MKT_RF: 시장 초과수익률
    - SMB: 소형주 프리미엄
    - HML: 가치주 프리미엄
    - RF: 무위험 수익률
    
    Returns:
        pd.DataFrame: 일별 팩터 수익률
    """
    factor_path = os.path.join(FACTOR_DIR, factor_file)
    
    if not os.path.exists(factor_path):
        raise FileNotFoundError(
            f"팩터 파일을 찾을 수 없습니다: {factor_path}\n"
            f"먼저 ff3_factor_builder.py를 실행하여 팩터를 생성하세요."
        )
    
    df = pd.read_csv(factor_path, parse_dates=['Date'], index_col='Date')
    df = df.sort_index()
    
    print(f"✅ 팩터 데이터 로딩 완료")
    print(f"   - 기간: {df.index.min().date()} ~ {df.index.max().date()}")
    print(f"   - 관측치: {len(df):,}개")
    
    return df


# ==========================================
# [함수] 개별 종목 데이터 로딩
# ==========================================

def load_stock_returns(ticker):
    """
    📊 개별 종목 수익률 데이터 로딩
    
    Args:
        ticker: 종목 코드 (예: "005930" = 삼성전자)
    
    Returns:
        pd.Series: 일별 수익률 (Date 인덱스)
    """
    stock_path = os.path.join(STOCK_DIR, f"{ticker}.csv")
    
    if not os.path.exists(stock_path):
        raise FileNotFoundError(f"종목 파일을 찾을 수 없습니다: {stock_path}")
    
    df = pd.read_csv(stock_path, parse_dates=['Date'], index_col='Date')
    df = df.sort_index()
    
    # ────────────────────────────────────────────────────────────────
    # 수익률 계산
    # 
    # 수익률 = (당일 종가 - 전일 종가) / 전일 종가
    # pct_change()가 이 계산을 자동으로 수행
    # ────────────────────────────────────────────────────────────────
    df['Return'] = df['Close'].pct_change()
    
    return df['Return'].dropna()


# ==========================================
# [함수] FF3 회귀분석 (단일 종목)
# ==========================================

def run_ff3_regression(stock_returns, factors, min_observations=60):
    """
    📈 FF3 회귀분석 실행 (단일 종목)
    
    ════════════════════════════════════════════════════════════════
    회귀모형:
    
        R_i - R_f = α + β₁(MKT-RF) + β₂(SMB) + β₃(HML) + ε
    
    왼쪽 변수 (종속변수, Dependent Variable):
        - R_i - R_f: 해당 종목의 초과수익률
        - 무위험 수익률을 빼는 이유: 순수한 "위험 프리미엄"만 분석
    
    오른쪽 변수 (독립변수, Independent Variables):
        - MKT-RF: 시장 초과수익률
        - SMB: 소형주 프리미엄
        - HML: 가치주 프리미엄
        - (상수항 α 포함)
    
    ════════════════════════════════════════════════════════════════
    
    왜 OLS(최소제곱법)를 사용하나?
    
    OLS는 다음을 최소화하는 β를 찾음:
        Σ(ε_t)² = Σ(R_i,t - R_f,t - α - β₁×MKT_t - β₂×SMB_t - β₃×HML_t)²
    
    가정:
    1. 선형성 (Linearity): 수익률과 팩터 간 선형 관계
    2. 동분산성 (Homoscedasticity): 오차항의 분산이 일정
    3. 자기상관 없음 (No Autocorrelation): 오차항 간 상관 없음
    4. 다중공선성 없음 (No Multicollinearity): 팩터 간 높은 상관 없음
    
    실무에서는 이산치(outlier), 이분산성, 자기상관 등을 고려하여
    Robust Standard Errors(HAC)를 사용하기도 함
    
    ════════════════════════════════════════════════════════════════
    
    Args:
        stock_returns: 종목 수익률 (pd.Series, Date 인덱스)
        factors: FF3 팩터 데이터프레임
        min_observations: 최소 관측치 수 (신뢰성 있는 회귀를 위해)
    
    Returns:
        dict: 회귀분석 결과 (계수, t값, p값, R² 등)
    """
    
    # ────────────────────────────────────────────────────────────────
    # 데이터 병합
    # 
    # 왜 inner join인가?
    # - 종목 데이터와 팩터 데이터의 날짜가 다를 수 있음
    # - 둘 다 존재하는 날짜만 사용 (결측치 방지)
    # ────────────────────────────────────────────────────────────────
    merged = pd.concat([stock_returns, factors], axis=1, join='inner')
    merged = merged.dropna()
    
    # ────────────────────────────────────────────────────────────────
    # 최소 관측치 확인
    # 
    # 왜 60개 이상인가?
    # - 회귀분석의 통계적 신뢰성
    # - 약 3개월 거래일 (252일/4 ≈ 63일)
    # - 자유도(degrees of freedom) 확보
    # ────────────────────────────────────────────────────────────────
    if len(merged) < min_observations:
        return None
    
    # ────────────────────────────────────────────────────────────────
    # 종속변수 (Y): 종목 초과수익률
    # 
    # 초과수익률 = 종목 수익률 - 무위험 수익률
    # 왜 초과수익률을 사용하나?
    # - 무위험으로 얻을 수 있는 수익을 뺀 "순수 위험 프리미엄"
    # - 팩터들도 초과수익률로 정의되어 있어 일관성 유지
    # ────────────────────────────────────────────────────────────────
    Y = merged['Return'] - merged['RF']
    
    # ────────────────────────────────────────────────────────────────
    # 독립변수 (X): FF3 팩터들
    # 
    # add_constant: 상수항(절편, α)을 추가
    # 상수항이 없으면 회귀선이 원점을 지나도록 강제됨
    # ────────────────────────────────────────────────────────────────
    X = merged[['MKT_RF', 'SMB', 'HML']]
    X = sm.add_constant(X)  # 상수항 추가 (α 추정을 위해)
    
    # ────────────────────────────────────────────────────────────────
    # OLS 회귀분석 실행
    # 
    # OLS (Ordinary Least Squares, 최소제곱법):
    # - 잔차의 제곱합을 최소화하는 계수 추정
    # - 가장 기본적이고 널리 사용되는 회귀 방법
    # ────────────────────────────────────────────────────────────────
    model = sm.OLS(Y, X)
    results = model.fit()
    
    # ────────────────────────────────────────────────────────────────
    # 결과 정리
    # ────────────────────────────────────────────────────────────────
    return {
        # ──────────────────────────────────────────────────────────
        # Alpha (α): 초과수익률
        # 
        # 의미: 3개 팩터로 설명되지 않는 "잔여 수익률"
        # α > 0: 팩터 대비 우수한 성과
        # α < 0: 팩터 대비 부진한 성과
        # α ≈ 0: 팩터에 의해 완전히 설명됨
        # 
        # 일별 α를 연환산하려면: α_annual ≈ α_daily × 252
        # ──────────────────────────────────────────────────────────
        'alpha': results.params['const'],
        'alpha_tstat': results.tvalues['const'],
        'alpha_pvalue': results.pvalues['const'],
        
        # ──────────────────────────────────────────────────────────
        # Market Beta (β_MKT): 시장 민감도
        # 
        # CAPM의 베타와 유사하지만, SMB/HML을 통제한 상태
        # 순수한 "시장 위험"에 대한 노출
        # ──────────────────────────────────────────────────────────
        'beta_mkt': results.params['MKT_RF'],
        'beta_mkt_tstat': results.tvalues['MKT_RF'],
        'beta_mkt_pvalue': results.pvalues['MKT_RF'],
        
        # ──────────────────────────────────────────────────────────
        # Size Beta (β_SMB): 규모 노출도
        # 
        # β_SMB > 0: 소형주 성격
        # β_SMB < 0: 대형주 성격
        # ──────────────────────────────────────────────────────────
        'beta_smb': results.params['SMB'],
        'beta_smb_tstat': results.tvalues['SMB'],
        'beta_smb_pvalue': results.pvalues['SMB'],
        
        # ──────────────────────────────────────────────────────────
        # Value Beta (β_HML): 가치/성장 노출도
        # 
        # β_HML > 0: 가치주 성격
        # β_HML < 0: 성장주 성격
        # ──────────────────────────────────────────────────────────
        'beta_hml': results.params['HML'],
        'beta_hml_tstat': results.tvalues['HML'],
        'beta_hml_pvalue': results.pvalues['HML'],
        
        # ──────────────────────────────────────────────────────────
        # R² (결정계수): 모형 설명력
        # 
        # "수익률 변동의 몇 %가 이 3개 팩터로 설명되는가?"
        # FF3는 일반적으로 70~95% (개별 종목 기준)
        # ──────────────────────────────────────────────────────────
        'r_squared': results.rsquared,
        
        # ──────────────────────────────────────────────────────────
        # Adjusted R²: 조정된 결정계수
        # 
        # 변수 수 증가에 따른 R² 부풀림을 보정
        # 모형 비교 시 더 적절한 지표
        # ──────────────────────────────────────────────────────────
        'adj_r_squared': results.rsquared_adj,
        
        # ──────────────────────────────────────────────────────────
        # 관측치 수
        # ──────────────────────────────────────────────────────────
        'n_observations': len(merged),
        
        # ──────────────────────────────────────────────────────────
        # 전체 모형 유의성 (F-statistic)
        # 
        # 귀무가설: 모든 β = 0 (팩터들이 수익률을 설명하지 못함)
        # p-value < 0.05면 모형이 유의함
        # ──────────────────────────────────────────────────────────
        'f_statistic': results.fvalue,
        'f_pvalue': results.f_pvalue
    }


# ==========================================
# [함수] 다수 종목 회귀분석
# ==========================================

def run_batch_regression(tickers, factors, min_observations=60):
    """
    📊 다수 종목에 대한 FF3 회귀분석
    
    Args:
        tickers: 종목 코드 리스트
        factors: FF3 팩터 데이터프레임
        min_observations: 최소 관측치
    
    Returns:
        pd.DataFrame: 전체 종목의 회귀분석 결과
    """
    results_list = []
    
    for ticker in tqdm(tickers, desc="Running FF3 Regressions"):
        try:
            stock_returns = load_stock_returns(ticker)
            result = run_ff3_regression(stock_returns, factors, min_observations)
            
            if result is not None:
                result['ticker'] = ticker
                results_list.append(result)
                
        except Exception as e:
            continue
    
    if results_list:
        return pd.DataFrame(results_list)
    return pd.DataFrame()


# ==========================================
# [함수] 결과 해석 및 출력
# ==========================================

def print_regression_result(result, ticker=""):
    """
    📝 회귀분석 결과 해석 및 출력
    
    결과 해석 가이드:
    
    1. Alpha (α)
       - α > 0 & p < 0.05: 유의한 양의 초과수익률 ✓
       - α ≈ 0 or p > 0.05: 팩터로 설명됨
       - α < 0 & p < 0.05: 유의한 음의 초과수익률 ✗
    
    2. Beta 해석
       - |t| > 1.96: 해당 팩터 노출이 유의함
       - 부호: 어떤 특성을 갖고 있는지
    
    3. R²
       - 높을수록 팩터 모형의 설명력이 좋음
       - 일반적으로 0.7 이상이면 양호
    """
    
    print("\n" + "="*70)
    print(f"   FF3 회귀분석 결과: {ticker}")
    print("="*70)
    
    # ────────────────────────────────────────────────────────────────
    # 모형 개요
    # ────────────────────────────────────────────────────────────────
    print(f"\n📊 모형 적합도")
    print(f"   - 관측치: {result['n_observations']:,}일")
    print(f"   - R²: {result['r_squared']:.4f} ({result['r_squared']*100:.1f}%)")
    print(f"   - Adjusted R²: {result['adj_r_squared']:.4f}")
    print(f"   - F-statistic: {result['f_statistic']:.2f} (p={result['f_pvalue']:.4f})")
    
    # ────────────────────────────────────────────────────────────────
    # 계수 결과 테이블
    # ────────────────────────────────────────────────────────────────
    print(f"\n📈 회귀계수 (Coefficients)")
    print("-"*70)
    print(f"{'변수':<12} {'계수':>12} {'t-stat':>10} {'p-value':>10} {'유의성':>10}")
    print("-"*70)
    
    # Alpha
    alpha_sig = "***" if result['alpha_pvalue'] < 0.01 else "**" if result['alpha_pvalue'] < 0.05 else "*" if result['alpha_pvalue'] < 0.1 else ""
    alpha_annual = result['alpha'] * 252 * 100  # 연환산 (%)
    print(f"{'Alpha':<12} {result['alpha']:>12.6f} {result['alpha_tstat']:>10.2f} {result['alpha_pvalue']:>10.4f} {alpha_sig:>10}")
    print(f"{'(연환산%)':<12} {alpha_annual:>12.2f}%")
    
    # Beta MKT
    mkt_sig = "***" if result['beta_mkt_pvalue'] < 0.01 else "**" if result['beta_mkt_pvalue'] < 0.05 else "*" if result['beta_mkt_pvalue'] < 0.1 else ""
    print(f"{'β_MKT':<12} {result['beta_mkt']:>12.4f} {result['beta_mkt_tstat']:>10.2f} {result['beta_mkt_pvalue']:>10.4f} {mkt_sig:>10}")
    
    # Beta SMB
    smb_sig = "***" if result['beta_smb_pvalue'] < 0.01 else "**" if result['beta_smb_pvalue'] < 0.05 else "*" if result['beta_smb_pvalue'] < 0.1 else ""
    print(f"{'β_SMB':<12} {result['beta_smb']:>12.4f} {result['beta_smb_tstat']:>10.2f} {result['beta_smb_pvalue']:>10.4f} {smb_sig:>10}")
    
    # Beta HML
    hml_sig = "***" if result['beta_hml_pvalue'] < 0.01 else "**" if result['beta_hml_pvalue'] < 0.05 else "*" if result['beta_hml_pvalue'] < 0.1 else ""
    print(f"{'β_HML':<12} {result['beta_hml']:>12.4f} {result['beta_hml_tstat']:>10.2f} {result['beta_hml_pvalue']:>10.4f} {hml_sig:>10}")
    
    print("-"*70)
    print("유의수준: *** p<0.01, ** p<0.05, * p<0.1")
    
    # ────────────────────────────────────────────────────────────────
    # 해석
    # ────────────────────────────────────────────────────────────────
    print(f"\n📝 결과 해석")
    print("-"*70)
    
    # Size 특성
    if result['beta_smb'] > 0.3 and result['beta_smb_pvalue'] < 0.05:
        print("  • Size: 소형주 특성 (Small Cap Tilt)")
    elif result['beta_smb'] < -0.3 and result['beta_smb_pvalue'] < 0.05:
        print("  • Size: 대형주 특성 (Large Cap Tilt)")
    else:
        print("  • Size: Size 중립적 또는 유의하지 않음")
    
    # Value 특성
    if result['beta_hml'] > 0.3 and result['beta_hml_pvalue'] < 0.05:
        print("  • Style: 가치주 특성 (Value Tilt)")
    elif result['beta_hml'] < -0.3 and result['beta_hml_pvalue'] < 0.05:
        print("  • Style: 성장주 특성 (Growth Tilt)")
    else:
        print("  • Style: Style 중립적 또는 유의하지 않음")
    
    # Alpha
    if result['alpha_pvalue'] < 0.05 and result['alpha'] > 0:
        print(f"  • Alpha: 유의한 양의 초과수익률 (+{alpha_annual:.1f}% 연환산)")
    elif result['alpha_pvalue'] < 0.05 and result['alpha'] < 0:
        print(f"  • Alpha: 유의한 음의 초과수익률 ({alpha_annual:.1f}% 연환산)")
    else:
        print("  • Alpha: 통계적으로 유의하지 않음 (팩터로 설명됨)")
    
    print("-"*70)


# ==========================================
# [함수] 결과 저장
# ==========================================

def save_results(results_df, filename="ff3_regression_results.csv"):
    """결과를 CSV로 저장"""
    save_path = os.path.join(OUTPUT_DIR, filename)
    results_df.to_csv(save_path, index=False)
    print(f"\n✅ 결과 저장 완료: {save_path}")
    return save_path


# ==========================================
# [메인] 실행
# ==========================================

if __name__ == '__main__':
    print("="*70)
    print("   Fama-French 3-Factor Regression Analysis")
    print("="*70)
    
    # ────────────────────────────────────────────────────────────────
    # 1. 팩터 데이터 로딩
    # ────────────────────────────────────────────────────────────────
    print("\n[Step 1] FF3 팩터 데이터 로딩...")
    try:
        factors = load_ff3_factors()
    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("\n먼저 ff3_factor_builder.py를 실행하세요:")
        print("  $ python ff3_factor_builder.py")
        exit(1)
    
    # ────────────────────────────────────────────────────────────────
    # 2. 예시: 개별 종목 분석
    # ────────────────────────────────────────────────────────────────
    print("\n[Step 2] 개별 종목 FF3 회귀분석 (예시)...")
    
    # 대표 종목 예시
    sample_tickers = [
        '005930',  # 삼성전자 (대형주, 반도체)
        '000660',  # SK하이닉스 (대형주, 반도체)
        '035420',  # NAVER (대형주, IT서비스)
        '005380',  # 현대차 (대형주, 자동차)
        '035720',  # 카카오 (대형주, IT서비스)
    ]
    
    print("\n" + "-"*70)
    print("대표 종목 FF3 분석 결과")
    print("-"*70)
    
    for ticker in sample_tickers:
        try:
            stock_returns = load_stock_returns(ticker)
            result = run_ff3_regression(stock_returns, factors)
            
            if result is not None:
                print_regression_result(result, ticker)
            else:
                print(f"\n⚠ {ticker}: 데이터 부족")
                
        except FileNotFoundError:
            print(f"\n⚠ {ticker}: 파일 없음")
            continue
    
    # ────────────────────────────────────────────────────────────────
    # 3. 전체 종목 배치 분석 (선택적)
    # ────────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("[Step 3] 전체 종목 배치 분석...")
    print("="*70)
    
    # 전체 종목 리스트 가져오기
    stock_files = glob(os.path.join(STOCK_DIR, "*.csv"))
    all_tickers = [os.path.basename(f).replace(".csv", "") for f in stock_files]
    # 숫자로만 구성된 종목코드만 (우선주 등 제외)
    all_tickers = [t for t in all_tickers if t.isdigit()]
    
    print(f"  -> 분석 대상 종목: {len(all_tickers):,}개")
    
    # 배치 분석 실행
    results_df = run_batch_regression(all_tickers, factors, min_observations=252)  # 최소 1년 데이터
    
    if not results_df.empty:
        # ────────────────────────────────────────────────────────────
        # 결과 요약
        # ────────────────────────────────────────────────────────────
        print("\n" + "="*70)
        print("   전체 종목 FF3 분석 요약")
        print("="*70)
        
        print(f"\n📊 분석 완료 종목: {len(results_df):,}개")
        
        print("\n📈 계수 분포 (중간값)")
        print("-"*50)
        print(f"  Alpha (연환산): {results_df['alpha'].median() * 252 * 100:.2f}%")
        print(f"  β_MKT: {results_df['beta_mkt'].median():.4f}")
        print(f"  β_SMB: {results_df['beta_smb'].median():.4f}")
        print(f"  β_HML: {results_df['beta_hml'].median():.4f}")
        print(f"  R²: {results_df['r_squared'].median():.4f}")
        
        # 유의한 Alpha를 가진 종목
        sig_alpha = results_df[results_df['alpha_pvalue'] < 0.05]
        pos_alpha = sig_alpha[sig_alpha['alpha'] > 0]
        neg_alpha = sig_alpha[sig_alpha['alpha'] < 0]
        
        print(f"\n📊 Alpha 유의성 (p < 0.05)")
        print(f"  - 양의 Alpha: {len(pos_alpha)}개 ({len(pos_alpha)/len(results_df)*100:.1f}%)")
        print(f"  - 음의 Alpha: {len(neg_alpha)}개 ({len(neg_alpha)/len(results_df)*100:.1f}%)")
        print(f"  - 유의하지 않음: {len(results_df) - len(sig_alpha)}개")
        
        # 결과 저장
        save_results(results_df)
        
        # Top/Bottom Alpha 종목
        print("\n🏆 Alpha Top 5 종목 (연환산)")
        print("-"*50)
        top5 = results_df.nlargest(5, 'alpha')[['ticker', 'alpha', 'alpha_pvalue', 'r_squared']]
        top5['alpha_annual'] = top5['alpha'] * 252 * 100
        for _, row in top5.iterrows():
            print(f"  {row['ticker']}: +{row['alpha_annual']:.1f}% (p={row['alpha_pvalue']:.4f}, R²={row['r_squared']:.2f})")
        
        print("\n⚠ Alpha Bottom 5 종목 (연환산)")
        print("-"*50)
        bottom5 = results_df.nsmallest(5, 'alpha')[['ticker', 'alpha', 'alpha_pvalue', 'r_squared']]
        bottom5['alpha_annual'] = bottom5['alpha'] * 252 * 100
        for _, row in bottom5.iterrows():
            print(f"  {row['ticker']}: {row['alpha_annual']:.1f}% (p={row['alpha_pvalue']:.4f}, R²={row['r_squared']:.2f})")
    
    print("\n🎉 FF3 회귀분석 완료!")
