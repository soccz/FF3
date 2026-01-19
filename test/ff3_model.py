# -*- coding: utf-8 -*-
"""
================================================================================
Fama-French 3-Factor Model (FF3) - 핵심 구현
================================================================================

📌 모델 수식 (Model Equation)
   R_i - R_f = a + b(MKT) + s(SMB) + h(HML) + e

   * MKT (Market): 시장 위험 (Market Risk)
   * SMB (Small Minus Big): 규모 효과 (Size Effect)
   * HML (High Minus Low): 가치 효과 (Value Effect)

📌 포트폴리오 구성 (Portfolio Sorts: 2x3)
   1. Size 분류 (2개): Small(S), Big(B) - 기준: 시가총액 중앙값(Median)
   2. Value 분류 (3개): High(H), Medium(M), Low(L) - 기준: B/M Ratio 상위 30%, 40%, 하위 30%
   
   => 총 6개 포트폴리오: S/L, S/M, S/H, B/L, B/M, B/H

📌 팩터 산출 공식 (Factor Formulas)
   * SMB = 1/3 (S/L + S/M + S/H) - 1/3 (B/L + B/M + B/H)
   * HML = 1/2 (S/H + B/H) - 1/2 (S/L + B/L)
"""

import pandas as pd
import numpy as np

def calculate_ff3_factors(stock_data):
    """
    Fama-French 3팩터(MKT, SMB, HML)를 계산합니다.
    """
    
    # [1] 데이터 준비 및 수익률 계산
    df = stock_data.copy()
    df['Return'] = df.groupby('Ticker')['Close'].pct_change()
    
    # B/M Ratio 계산 (Book-to-Market)
    # PBR이 있으면: B/M = 1 / PBR
    if 'PBR' in df.columns:
        df['BM'] = 1 / df['PBR']
    else:
        raise ValueError("데이터에 'PBR' 컬럼이 필요합니다.")

    # [2] 포트폴리오 분류 (Sorting)
    # 시점: 매년 6월 말 리밸런싱 가정 (여기서는 단순화를 위해 매월/매일 재산정 로직으로 표현)
    # 실제 논문 구현: t년 6월 시가총액 & t-1년 12월 B/M 사용
    
    def classify_stocks(date_group):
        # 1. Size 분류 (Median Breakpoint)
        size_median = date_group['MarketCap'].median()
        date_group['Size_Port'] = np.where(date_group['MarketCap'] < size_median, 'S', 'B')
        
        # 2. Value 분류 (30%, 70% Breakpoints)
        bm_30 = date_group['BM'].quantile(0.3)
        bm_70 = date_group['BM'].quantile(0.7)
        
        conditions = [
            (date_group['BM'] <= bm_30),  # Low B/M (Growth)
            (date_group['BM'] >= bm_70)   # High B/M (Value)
        ]
        choices = ['L', 'H']
        date_group['Value_Port'] = np.select(conditions, choices, default='M') # Medium
        
        return date_group

    # 날짜별로 종목 분류 실행
    df = df.groupby('Date').apply(classify_stocks)
    
    # [3] 6개 포트폴리오 수익률 계산 (Value-Weighted)
    # Portfolio: S/L, S/M, S/H, B/L, B/M, B/H
    
    portfolios = df.groupby(['Date', 'Size_Port', 'Value_Port']).apply(
        lambda x: np.average(x['Return'], weights=x['MarketCap']) 
        if x['MarketCap'].sum() > 0 else np.nan
    ).unstack(level=[1, 2]) # Columns: (Size, Value)
    
    # [4] 팩터 산출 (Factor Construction)
    
    # SMB (Small Minus Big)
    # 소형주 평균 수익률 - 대형주 평균 수익률
    small_ret = (portfolios[('S', 'L')] + portfolios[('S', 'M')] + portfolios[('S', 'H')]) / 3
    big_ret   = (portfolios[('B', 'L')] + portfolios[('B', 'M')] + portfolios[('B', 'H')]) / 3
    smb = small_ret - big_ret
    
    # HML (High Minus Low)
    # 가치주(High B/M) 평균 - 성장주(Low B/M) 평균
    high_ret = (portfolios[('S', 'H')] + portfolios[('B', 'H')]) / 2
    low_ret  = (portfolios[('S', 'L')] + portfolios[('B', 'L')]) / 2
    hml = high_ret - low_ret
    
    return pd.DataFrame({'SMB': smb, 'HML': hml})

# ==============================================================================
# 실행 예시
# ==============================================================================
if __name__ == "__main__":
    print("📌 FF3 팩터 계산 로직 준비 완료")
    print("   사용법: factors = calculate_ff3_factors(stock_data)")
