# -*- coding: utf-8 -*-
"""
================================================================================
CAPM (Capital Asset Pricing Model) - 핵심 구현
================================================================================

📌 모델 수식 (Model Equation)
   E(R_i) - R_f = β_i * (E(R_m) - R_f)

   * R_i: 개별 자산 수익률
   * R_f: 무위험 수익률 (Risk-Free Rate)
   * R_m: 시장 포트폴리오 수익률 (Market Return)
   * β_i: 체계적 위험 (Systematic Risk)

📌 핵심 로직 (Core Logic)
   1. 시장 포트폴리오(Market Portfolio) 구성: 전체 종목 대상
   2. 가중치 계산 (Value-Weighted): 시가총액 비중으로 가중 평균
   3. 팩터 산출: MKT = R_m - R_f
"""

import pandas as pd
import numpy as np

def calculate_capm_factor(stock_data, risk_free_rate=0.025):
    """
    CAPM의 유일한 팩터인 '시장 초과 수익률(Market Excess Return)'을 계산합니다.
    """
    
    # [1] 데이터 전처리
    # 유효한 종가와 시가총액이 있는 데이터만 사용
    df = stock_data.dropna(subset=['Close', 'MarketCap']).copy()
    
    # [2] 수익률 계산 (Return Calculation)
    # R_t = (P_t / P_{t-1}) - 1
    df['Return'] = df.groupby('Ticker')['Close'].pct_change()
    df = df.dropna(subset=['Return'])
    
    # [3] 시장 포트폴리오 수익률 (R_m) 계산
    # 이론: 시장 전체의 시가총액 가중 평균 수익률
    # Formula: R_m = Σ (w_i * R_i), where w_i = MarketCap_i / Σ MarketCap_j
    
    def weighted_avg_return(group):
        if group['MarketCap'].sum() == 0:
            return np.nan
        weights = group['MarketCap'] / group['MarketCap'].sum()
        return (group['Return'] * weights).sum()

    # 일별 시장 수익률 산출
    market_return = df.groupby('Date').apply(weighted_avg_return)
    
    # [4] 팩터 계산 (MKT Factor)
    # MKT = R_m - R_f
    rf_daily = (1 + risk_free_rate) ** (1/252) - 1  # 연이율 -> 일별 환산
    mkt_factor = market_return - rf_daily
    
    # 결과 정리
    factors = pd.DataFrame({
        'MKT': market_return,  # R_m
        'RF': rf_daily,        # R_f
        'MKT-RF': mkt_factor   # R_m - R_f (Final Factor)
    })
    
    return factors

# ==============================================================================
# 실행 예시 (Usage Example)
# ==============================================================================
if __name__ == "__main__":
    # 데이터 로딩 부분은 별도 모듈(krx_data.py) 또는 로더 사용 가정
    print("📌 CAPM 팩터 계산 로직 준비 완료")
    print("   사용법: factors = calculate_capm_factor(stock_data)")
