# -*- coding: utf-8 -*-
"""
================================================================================
Fama-French 5-Factor Model (FF5) - 핵심 구현
================================================================================

📌 모델 수식 (Model Equation)
   R_i - R_f = a + b(MKT) + s(SMB) + h(HML) + r(RMW) + c(CMA) + e

   * 기존 3팩터 (MKT, SMB, HML) + 추가 2팩터:
   * RMW (Robust Minus Weak): 수익성 효과 (Profitability)
     - 영업이익(Operating Profit)이 높은 기업(Robust) vs 낮은 기업(Weak)
   * CMA (Conservative Minus Aggressive): 투자 효과 (Investment)
     - 자산증가율(Asset Growth)이 낮은 기업(Conservative) vs 높은 기업(Aggressive)

📌 포트폴리오 구성 (Portfolio Sorts: 2x3 for each factor)
   FF5에서의 SMB는 3가지 분류의 평균을 사용합니다.
   
   1. Size-Value 분류 (2x3): SMB_BM, HML 산출
   2. Size-OP 분류 (2x3): SMB_OP, RMW 산출
   3. Size-Inv 분류 (2x3): SMB_Inv, CMA 산출

📌 팩터 산출 공식
   * SMB = (SMB_BM + SMB_OP + SMB_Inv) / 3
   * RMW = 1/2 (S/R + B/R) - 1/2 (S/W + B/W)
   * CMA = 1/2 (S/C + B/C) - 1/2 (S/A + B/A)
"""

import pandas as pd
import numpy as np

def calculate_ff5_factors(stock_data):
    """
    Fama-French 5팩터를 계산합니다.
    주의: 이 코드는 'OperatingProfit'(영업이익), 'AssetGrowth'(자산증가율) 데이터가 있다고 가정합니다.
    """
    
    df = stock_data.copy()
    df['Return'] = df.groupby('Ticker')['Close'].pct_change()
    
    # [데이터 요구사항 체크]
    required_cols = ['MarketCap', 'BM', 'OperatingProfit', 'AssetGrowth']
    # 실제 데이터셋에 맞춰 컬럼명 조정 필요
    
    def construct_2x3_portfolios(data, sort_variable, breakpoints):
        """
        공통 2x3 포트폴리오 구성 함수
        args:
            sort_variable: 분류 기준 변수 (예: 'BM', 'OperatingProfit', 'AssetGrowth')
            breakpoints: [0.3, 0.7] 형태의 분위수 기준
        """
        # 1. Size 분류
        size_med = data['MarketCap'].median()
        data['Size_Port'] = np.where(data['MarketCap'] < size_med, 'S', 'B')
        
        # 2. 제2 변수 분류
        v_30 = data[sort_variable].quantile(breakpoints[0])
        v_70 = data[sort_variable].quantile(breakpoints[1])
        
        conditions = [
            (data[sort_variable] <= v_30),
            (data[sort_variable] >= v_70)
        ]
        # 변수 성격에 따라 High/Low 정의가 다름을 주의
        choices = ['Low', 'High'] 
        data['Factor_Port'] = np.select(conditions, choices, default='Mid')
        
        # 3. 포트폴리오 수익률 (가중평균)
        # 결과: S/Low, S/Mid, S/High, B/Low, B/Mid, B/High
        ports = data.groupby(['Size_Port', 'Factor_Port']).apply(
            lambda x: np.average(x['Return'], weights=x['MarketCap']) 
            if x['MarketCap'].sum() > 0 else np.nan
        )
        return ports

    # 날짜별 그룹핑 적용을 위한 wrapper
    def calc_daily_factors(daily_df):
        factors = {}
        
        # ----------------------------------------------------------------------
        # 1. Value Factor (HML) & SMB_BM
        # ----------------------------------------------------------------------
        # HML: High B/M - Low B/M
        if 'BM' in daily_df.columns:
            rets = construct_2x3_portfolios(daily_df.copy(), 'BM', [0.3, 0.7])
            
            # HML = (SH + BH)/2 - (SL + BL)/2
            hml = (rets['S']['High'] + rets['B']['High'])/2 - \
                  (rets['S']['Low'] + rets['B']['Low'])/2
            
            # SMB_BM = (SL + SM + SH)/3 - (BL + BM + BH)/3
            smb_bm = rets['S'].mean() - rets['B'].mean()
            
            factors['HML'] = hml
            factors['SMB_BM'] = smb_bm

        # ----------------------------------------------------------------------
        # 2. Profitability Factor (RMW) & SMB_OP
        # ----------------------------------------------------------------------
        # RMW: Robust(High OP) - Weak(Low OP)
        if 'OperatingProfit' in daily_df.columns:
            rets = construct_2x3_portfolios(daily_df.copy(), 'OperatingProfit', [0.3, 0.7])
            
            # RMW = (SR + BR)/2 - (SW + BW)/2
            rmw = (rets['S']['High'] + rets['B']['High'])/2 - \
                  (rets['S']['Low'] + rets['B']['Low'])/2
            
            smb_op = rets['S'].mean() - rets['B'].mean()
            
            factors['RMW'] = rmw
            factors['SMB_OP'] = smb_op

        # ----------------------------------------------------------------------
        # 3. Investment Factor (CMA) & SMB_Inv
        # ----------------------------------------------------------------------
        # CMA: Conservative(Low Inv) - Aggressive(High Inv)
        # 주의: 자산성장률(Inv)은 낮을수록(Conservative) 좋음 -> Low가 Long 포지션
        if 'AssetGrowth' in daily_df.columns:
            rets = construct_2x3_portfolios(daily_df.copy(), 'AssetGrowth', [0.3, 0.7])
            
            # CMA = (SC + BC)/2 - (SA + BA)/2
            # 여기서 'Low' growth가 Conservative(좋은 것), 'High' growth가 Aggressive
            cma = (rets['S']['Low'] + rets['B']['Low'])/2 - \
                  (rets['S']['High'] + rets['B']['High'])/2
            
            smb_inv = rets['S'].mean() - rets['B'].mean()
            
            factors['CMA'] = cma
            factors['SMB_Inv'] = smb_inv
            
        return pd.Series(factors)

    # 전체 날짜에 대해 적용
    daily_factors = df.groupby('Date').apply(calc_daily_factors)
    
    # --------------------------------------------------------------------------
    # 최종 SMB 통합
    # SMB = (SMB_BM + SMB_OP + SMB_Inv) / 3
    # --------------------------------------------------------------------------
    smb_cols = [c for c in daily_factors.columns if 'SMB' in c]
    if smb_cols:
        daily_factors['SMB'] = daily_factors[smb_cols].mean(axis=1)
        
    return daily_factors[['SMB', 'HML', 'RMW', 'CMA']]

# ==============================================================================
# 실행 예시
# ==============================================================================
if __name__ == "__main__":
    print("📌 FF5 팩터 계산 로직 준비 완료")
    print("   주의: 입력 데이터에 OperatingProfit(영업이익/자산), AssetGrowth(자산증가율) 컬럼 필")
