# -*- coding: utf-8 -*-
"""
================================================================================
Fama-French 3-Factor Model (FF3) - 한국 시장 팩터 구축
================================================================================

📚 이론적 배경 (Theoretical Background)
================================================================================

1. CAPM의 한계
   -------------
   기존 CAPM(자본자산가격결정모형)은 주식 수익률을 시장 수익률 하나로만 설명:
   
       R_i - R_f = α + β(R_m - R_f) + ε
   
   하지만 실증 연구 결과, CAPM으로 설명되지 않는 "이상현상(anomalies)"이 발견:
   - Size Effect: 소형주가 대형주보다 높은 수익률을 보임
   - Value Effect: 저PBR(고B/M) 주식이 고PBR 주식보다 높은 수익률을 보임


2. Fama-French 3-Factor Model (1993)
   ----------------------------------
   Eugene Fama와 Kenneth French가 제안한 3요인 모델:
   
       R_i - R_f = α + β_MKT(R_m - R_f) + β_SMB(SMB) + β_HML(HML) + ε
   
   각 팩터의 의미:
   
   [MKT] Market Risk Premium (시장 위험 프리미엄)
         = R_m - R_f (시장 수익률 - 무위험 수익률)
         -> 체계적 위험(systematic risk)에 대한 보상
         -> CAPM의 유일한 팩터
   
   [SMB] Small Minus Big (규모 프리미엄)
         = 소형주 포트폴리오 수익률 - 대형주 포트폴리오 수익률
         -> 소형주가 갖는 추가적 위험에 대한 보상
         -> 이론: 소형주는 유동성v, 정보비대칭^, 파산위험^ -> 추가 수익률 요구
   
   [HML] High Minus Low (가치 프리미엄)
         = 가치주(고 B/M) 포트폴리오 수익률 - 성장주(저 B/M) 포트폴리오 수익률
         -> B/M = Book Value / Market Value = 장부가치 / 시장가치
         -> 가치주(저평가 주식)가 갖는 추가적 위험에 대한 보상
         -> 이론: 가치주는 재무적 곤경(financial distress) 위험^ -> 추가 수익률 요구


3. 왜 FF3 모델이 중요한가?
   ----------------------
   - CAPM보다 주식 수익률 변동의 약 90%를 설명 (CAPM: ~70%)
   - 펀드 매니저의 성과 평가 (alpha 측정)
   - 퀀트 투자 전략의 기초
   - 자본비용 추정 (기업가치평가)


4. 한국 시장 적용 시 고려사항
   -------------------------
   - 한국은 선진국과 시장 구조가 다름 (재벌 구조, 개인투자자 비중 등)
   - 무위험 수익률: 한국은행 기준금리 또는 국고채 금리 사용
   - 시장 지수: KOSPI를 시장 포트폴리오로 사용


================================================================================

📝 구현 방법론 (Implementation Methodology) - Fama & French 원본 방법론
================================================================================

Fama & French 원래 방법론 (본 코드에서 구현):
1. 매년 6월 말 기준으로 포트폴리오 재구성 (1년에 1번 리밸런싱)
2. 시가총액: t-1년 12월 말 AND t년 6월 말 데이터 모두 필요
3. Book Equity: t-1년 회계연도 말 (12월 결산 기준) - Positive BE만 사용
4. B/M = BE(t-1년 12월) / ME(t-1년 12월)
5. Size 분류: t년 6월 말 시가총액 중간값 기준
6. B/M 분류: 30/40/30 분위 (상위 30% = Value, 하위 30% = Growth)
7. 포트폴리오 유지: t년 7월 ~ t+1년 6월 (1년간)
8. 2×3 = 6개 포트폴리오 구성: S/L, S/M, S/H, B/L, B/M, B/H
9. 시가총액 가중평균 수익률 계산
10. 팩터 계산:
    - SMB = (S/L + S/M + S/H)/3 - (B/L + B/M + B/H)/3
    - HML = (S/H + B/H)/2 - (S/L + B/L)/2

참고: Fama and French, 1993, "Common Risk Factors in the Returns on Stocks and Bonds"

================================================================================
"""

import os
import time
import pandas as pd
import numpy as np
from glob import glob
from tqdm import tqdm
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


# ==========================================
# [설정] Configuration
# ==========================================
"""
📌 경로 설정
   - STOCK_DIR: 개별 종목 일별 데이터 (종가, PBR, BPS, 시가총액)
   - INDEX_DIR: KOSPI 지수 데이터
   - OUTPUT_DIR: 생성된 팩터 데이터 저장 경로
"""
BASE_DIR = "./krx_data_final"
STOCK_DIR = os.path.join(BASE_DIR, "stock")
INDEX_DIR = os.path.join(BASE_DIR, "index")
OUTPUT_DIR = "./ff3_factors"

"""
📌 무위험 수익률 (Risk-Free Rate)
   
   이론적 배경:
   - 무위험 수익률은 "위험 없이" 얻을 수 있는 수익률
   - 주로 국채 수익률 또는 중앙은행 기준금리 사용
   - 한국: 한국은행 기준금리, 국고채 3개월물 등
   
   왜 필요한가?
   - 초과수익률(excess return) 계산의 기준점
   - R_i - R_f = 해당 자산이 "무위험 대비" 얼마나 더 벌었는가?
   
   여기서는 연 2.5%를 가정 (실제로는 시계열 데이터 사용이 더 정확)
"""
RISK_FREE_RATE_ANNUAL = 0.025  # 연 2.5%

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# [함수] 데이터 로딩 (Data Loading)
# ==========================================

def load_market_index():
    """
    📊 KOSPI 지수 데이터 로딩
    
    왜 KOSPI를 사용하나?
    ---------------------
    - FF3에서 "시장 포트폴리오"는 이론적으로 모든 위험자산을 포함해야 함
    - 실무에서는 해당 국가의 대표 주가지수를 시장 대용치(market proxy)로 사용
    - 한국: KOSPI (전체 시장), 미국: S&P 500 또는 CRSP 지수
    
    Returns:
        pd.DataFrame: KOSPI 일별 종가 데이터
    """
    kospi_path = os.path.join(INDEX_DIR, "KOSPI.csv")
    df = pd.read_csv(kospi_path, parse_dates=['Date'], index_col='Date')
    df = df.sort_index()
    return df


def load_all_stocks():
    """
    📊 모든 종목 데이터 로딩
    
    필요한 데이터:
    -------------
    1. Close (종가): 수익률 계산에 사용
    2. MarketCap (시가총액): SMB 팩터 계산 (Big/Small 분류)
    3. PBR: HML 팩터 계산 (B/M = 1/PBR)
    
    왜 시가총액 가중이 중요한가?
    ---------------------------
    - 단순 평균: 모든 종목에 동일 가중치 -> 소형주 영향력 과대평가
    - 시가총액 가중: 실제 시장 상황 반영 -> 대형주의 영향력 적절히 반영
    - 투자자가 실제로 달성 가능한 수익률에 가까움
    
    Returns:
        pd.DataFrame: 전체 종목의 통합 데이터
    """
    stock_files = glob(os.path.join(STOCK_DIR, "*.csv"))
    
    all_data = []
    for file in tqdm(stock_files, desc="Loading Stock Data"):
        try:
            # ────────────────────────────────────────────
            # 종목 코드 추출
            # 파일명이 "005930.csv"이면 ticker = "005930" (삼성전자)
            # ────────────────────────────────────────────
            ticker = os.path.basename(file).replace(".csv", "")
            
            # ────────────────────────────────────────────
            # 특수 종목 제외
            # 우선주(숫자가 아닌 코드)는 보통주와 별개로 취급
            # 예: 005935 (삼성전자우) 같은 경우 제외
            # 여기서는 순수 숫자 코드만 포함
            # ────────────────────────────────────────────
            if not ticker.isdigit():
                continue
                
            df = pd.read_csv(file, parse_dates=['Date'])
            
            # ────────────────────────────────────────────
            # 필수 컬럼 확인
            # Close: 수익률 계산
            # MarketCap: Size 분류 (SMB)
            # PBR: Value 분류 (HML) - 없어도 진행 가능
            # ────────────────────────────────────────────
            required_cols = ['Date', 'Close', 'MarketCap']
            if not all(col in df.columns for col in required_cols):
                continue
            
            df['Ticker'] = ticker
            all_data.append(df)
            
        except Exception as e:
            continue
    
    if all_data:
        return pd.concat(all_data, ignore_index=True)
    return pd.DataFrame()


# ==========================================
# [함수] FF3 팩터 구축 - Fama-French 원본 방법론
# ==========================================

def construct_ff3_factors_annual(stock_data):
    """
    📊 FF3 팩터 구축 - Fama-French 원본 방법론 (연간 리밸런싱)
    
    ════════════════════════════════════════════════════════════════
    Fama-French 원본 방법론
    ════════════════════════════════════════════════════════════════
    
    [시간 구조]
    
    t-1년 12월 말:
        - Book Equity (BE) 확정 (회계연도 말)
        - Market Equity (ME) 확정 → B/M 계산에 사용
    
    t년 6월 말:
        - Market Equity (ME) 확정 → Size 분류에 사용
        - 포트폴리오 구성
    
    t년 7월 ~ t+1년 6월:
        - 구성된 포트폴리오 유지 (1년간)
        - 일별/월별 수익률 계산
    
    ────────────────────────────────────────────────────────────────
    
    [Size 분류 - Small vs Big]
    
    t년 6월 말 시가총액 중간값(median) 기준 분류:
    - Small: 시가총액 < 중간값
    - Big: 시가총액 ≥ 중간값
    
    왜 6월 시가총액인가?
    - 포트폴리오 구성 직전 시점의 가장 최신 시장 정보 사용
    - Look-ahead bias 없이 사용 가능한 최신 데이터
    
    ────────────────────────────────────────────────────────────────
    
    [Value 분류 - High vs Low B/M]
    
    B/M = BE(t-1년 12월) / ME(t-1년 12월)
    
    왜 t-1년 12월 ME를 사용하나?
    - BE는 t-1년 회계연도 말 데이터
    - 동일 시점의 ME로 나눠야 일관성 유지
    - t년 6월 ME 사용 시 timing mismatch 발생
    
    분류 기준 (NYSE breakpoints 사용 - 원본):
    - High (H): B/M 상위 30% -> 가치주 (저평가, 저PBR)
    - Medium (M): B/M 중간 40% -> 중립
    - Low (L): B/M 하위 30% -> 성장주 (고평가, 고PBR)
    
    ────────────────────────────────────────────────────────────────
    
    [Positive Book Equity 조건]
    
    Fama-French 원본: "positive book equity data for t-1"
    - BE > 0인 종목만 포함
    - BE < 0: 자본잠식 기업 → 분석에서 제외
    - PBR > 0으로 대체 가능 (BE > 0이면 PBR > 0)
    
    ────────────────────────────────────────────────────────────────
    
    [6개 포트폴리오 구성]
    
                    Low B/M     Medium B/M    High B/M
                    (성장주)                   (가치주)
    Small (소형)    S/L         S/M           S/H
    Big (대형)      B/L         B/M           B/H
    
    ════════════════════════════════════════════════════════════════
    
    Args:
        stock_data: 전체 종목 데이터 (Date, Ticker, Close, MarketCap, PBR)
    
    Returns:
        pd.DataFrame: 일별 팩터 수익률 (MKT, SMB, HML, RF, MKT_RF)
    """
    
    print("\n" + "="*60)
    print("[1] 데이터 전처리 (Data Preprocessing)")
    print("="*60)
    
    # ────────────────────────────────────────────────────────────────
    # 날짜 파싱 및 정렬
    # ────────────────────────────────────────────────────────────────
    stock_data['Date'] = pd.to_datetime(stock_data['Date'])
    
    # ────────────────────────────────────────────────────────────────
    # 결측치 및 이상치 제거
    # ────────────────────────────────────────────────────────────────
    stock_data = stock_data.dropna(subset=['Close', 'MarketCap'])
    stock_data = stock_data[stock_data['MarketCap'] > 0]
    stock_data = stock_data[stock_data['Close'] > 0]
    print(f"  -> 유효 데이터: {len(stock_data):,} 행")
    
    # ────────────────────────────────────────────────────────────────
    # B/M (Book-to-Market) 계산
    # B/M = 1 / PBR
    # Positive BE 조건: PBR > 0
    # ────────────────────────────────────────────────────────────────
    if 'PBR' in stock_data.columns:
        stock_data = stock_data[stock_data['PBR'] > 0].copy()
        stock_data['BM'] = 1 / stock_data['PBR']
        print(f"  -> B/M 계산 완료 (PBR > 0 = Positive BE 종목만 포함)")
    else:
        print("  ⚠ Warning: PBR 데이터 없음 -> HML 팩터는 NaN으로 처리")
        stock_data['BM'] = np.nan
    
    # ────────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("[2] 종목별 수익률 계산 (Return Calculation)")
    print("="*60)
    # ────────────────────────────────────────────────────────────────
    
    stock_data = stock_data.sort_values(['Ticker', 'Date'])
    stock_data['Return'] = stock_data.groupby('Ticker')['Close'].pct_change()
    
    # 극단적 수익률 제거
    original_count = len(stock_data)
    stock_data = stock_data[(stock_data['Return'] > -1) & (stock_data['Return'] < 1)]
    filtered_count = original_count - len(stock_data)
    print(f"  -> 수익률 계산 완료")
    print(f"  -> 극단치 제거: {filtered_count:,}개 (일일 수익률 ±100% 초과)")
    
    # ────────────────────────────────────────────────────────────────
    # 연도/월 정보 추가
    # ────────────────────────────────────────────────────────────────
    stock_data['Year'] = stock_data['Date'].dt.year
    stock_data['Month'] = stock_data['Date'].dt.month
    
    # ────────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("[3] 연간 포트폴리오 구성 (Annual Portfolio Formation)")
    print("="*60)
    # ────────────────────────────────────────────────────────────────
    
    # ════════════════════════════════════════════════════════════════
    # Step 1: 각 연도별로 포트폴리오 구성 기준 데이터 추출
    # ════════════════════════════════════════════════════════════════
    
    years = sorted(stock_data['Year'].unique())
    portfolio_assignments = {}  # {(year, ticker): portfolio}
    
    for year in years[1:]:  # 첫 해는 t-1 데이터가 없으므로 제외
        print(f"\n  📅 {year}년 포트폴리오 구성...")
        
        # ────────────────────────────────────────────────────────────
        # t-1년 12월 데이터: BE(via PBR), ME (B/M 계산용)
        # ────────────────────────────────────────────────────────────
        dec_prev_year = stock_data[
            (stock_data['Year'] == year - 1) & 
            (stock_data['Month'] == 12)
        ].copy()
        
        if len(dec_prev_year) == 0:
            print(f"    ⚠ {year-1}년 12월 데이터 없음 -> 스킵")
            continue
        
        # 12월 마지막 거래일 데이터만 추출
        dec_last_day = dec_prev_year.groupby('Ticker').last().reset_index()
        
        # ────────────────────────────────────────────────────────────
        # t년 6월 데이터: ME (Size 분류용)
        # ────────────────────────────────────────────────────────────
        june_data = stock_data[
            (stock_data['Year'] == year) & 
            (stock_data['Month'] == 6)
        ].copy()
        
        if len(june_data) == 0:
            print(f"    ⚠ {year}년 6월 데이터 없음 -> 스킵")
            continue
        
        # 6월 마지막 거래일 데이터만 추출
        june_last_day = june_data.groupby('Ticker').last().reset_index()
        
        # ────────────────────────────────────────────────────────────
        # 두 시점 모두 데이터가 있는 종목만 선택
        # "market equity data for December of t-1 and June of t"
        # ────────────────────────────────────────────────────────────
        common_tickers = set(dec_last_day['Ticker']) & set(june_last_day['Ticker'])
        
        dec_last_day = dec_last_day[dec_last_day['Ticker'].isin(common_tickers)]
        june_last_day = june_last_day[june_last_day['Ticker'].isin(common_tickers)]
        
        print(f"    -> t-1년 12월 & t년 6월 공통 종목: {len(common_tickers)}개")
        
        if len(common_tickers) < 30:
            print(f"    ⚠ 종목 수 부족 -> 스킵")
            continue
        
        # ────────────────────────────────────────────────────────────
        # B/M 계산: BE(t-1년 12월) / ME(t-1년 12월)
        # 여기서는 PBR로 대체: B/M = 1/PBR (t-1년 12월 기준)
        # ────────────────────────────────────────────────────────────
        dec_last_day = dec_last_day.set_index('Ticker')
        june_last_day = june_last_day.set_index('Ticker')
        
        # ────────────────────────────────────────────────────────────
        # Size 분류: t년 6월 시가총액 기준
        # ────────────────────────────────────────────────────────────
        median_cap_june = june_last_day['MarketCap'].median()
        june_last_day['Size'] = np.where(
            june_last_day['MarketCap'] >= median_cap_june, 'B', 'S'
        )
        
        # ────────────────────────────────────────────────────────────
        # Value 분류: t-1년 12월 B/M 기준
        # ────────────────────────────────────────────────────────────
        valid_bm = dec_last_day['BM'].dropna()
        if len(valid_bm) > 0:
            bm_30 = valid_bm.quantile(0.3)  # 하위 30% 경계
            bm_70 = valid_bm.quantile(0.7)  # 상위 30% 경계
            
            def classify_bm(x):
                if pd.isna(x):
                    return 'M'
                elif x <= bm_30:
                    return 'L'  # Low B/M = Growth
                elif x >= bm_70:
                    return 'H'  # High B/M = Value
                else:
                    return 'M'  # Medium = Neutral
            
            dec_last_day['Value'] = dec_last_day['BM'].apply(classify_bm)
        else:
            dec_last_day['Value'] = 'M'
        
        # ────────────────────────────────────────────────────────────
        # 포트폴리오 할당: Size(6월) + Value(12월)
        # ────────────────────────────────────────────────────────────
        for ticker in common_tickers:
            size = june_last_day.loc[ticker, 'Size']
            value = dec_last_day.loc[ticker, 'Value']
            portfolio = f"{size}/{value}"
            portfolio_assignments[(year, ticker)] = portfolio
        
        # 포트폴리오 분포 출력
        pf_counts = pd.Series([portfolio_assignments[(year, t)] for t in common_tickers]).value_counts()
        print(f"    -> 포트폴리오 분포: {dict(pf_counts)}")
    
    # ════════════════════════════════════════════════════════════════
    # Step 2: 일별 팩터 수익률 계산 (7월~익년 6월)
    # ════════════════════════════════════════════════════════════════
    
    print("\n" + "="*60)
    print("[4] 일별 팩터 수익률 계산 (Factor Return Calculation)")
    print("="*60)
    
    factor_returns = []
    
    for date in tqdm(sorted(stock_data['Date'].unique()), desc="Computing FF3 Factors"):
        year = date.year
        month = date.month
        
        # ────────────────────────────────────────────────────────────
        # 포트폴리오 유효 기간 결정
        # 7월~12월: 해당 연도 6월에 구성된 포트폴리오 사용
        # 1월~6월: 전년도 6월에 구성된 포트폴리오 사용
        # ────────────────────────────────────────────────────────────
        if month >= 7:
            formation_year = year
        else:
            formation_year = year - 1
        
        # 해당 날짜 데이터
        daily_data = stock_data[stock_data['Date'] == date].copy()
        
        if len(daily_data) < 10:
            continue
        
        # 포트폴리오 할당
        daily_data['Portfolio'] = daily_data['Ticker'].apply(
            lambda t: portfolio_assignments.get((formation_year, t), None)
        )
        
        # 포트폴리오가 할당된 종목만 사용
        daily_data = daily_data[daily_data['Portfolio'].notna()]
        
        if len(daily_data) < 10:
            continue
        
        # ────────────────────────────────────────────────────────────
        # 포트폴리오별 시가총액 가중평균 수익률
        # ────────────────────────────────────────────────────────────
        portfolio_returns = {}
        portfolios = ['S/L', 'S/M', 'S/H', 'B/L', 'B/M', 'B/H']
        
        for pf in portfolios:
            pf_data = daily_data[daily_data['Portfolio'] == pf]
            if len(pf_data) > 0 and pf_data['MarketCap'].sum() > 0:
                weights = pf_data['MarketCap'] / pf_data['MarketCap'].sum()
                portfolio_returns[pf] = (pf_data['Return'] * weights).sum()
            else:
                portfolio_returns[pf] = np.nan
        
        # ────────────────────────────────────────────────────────────
        # SMB 계산
        # SMB = 1/3(S/L + S/M + S/H) - 1/3(B/L + B/M + B/H)
        # ────────────────────────────────────────────────────────────
        small_ret = np.nanmean([
            portfolio_returns.get('S/L', np.nan),
            portfolio_returns.get('S/M', np.nan),
            portfolio_returns.get('S/H', np.nan)
        ])
        big_ret = np.nanmean([
            portfolio_returns.get('B/L', np.nan),
            portfolio_returns.get('B/M', np.nan),
            portfolio_returns.get('B/H', np.nan)
        ])
        smb = small_ret - big_ret if not (np.isnan(small_ret) or np.isnan(big_ret)) else np.nan
        
        # ────────────────────────────────────────────────────────────
        # HML 계산
        # HML = 1/2(S/H + B/H) - 1/2(S/L + B/L)
        # ────────────────────────────────────────────────────────────
        high_ret = np.nanmean([
            portfolio_returns.get('S/H', np.nan),
            portfolio_returns.get('B/H', np.nan)
        ])
        low_ret = np.nanmean([
            portfolio_returns.get('S/L', np.nan),
            portfolio_returns.get('B/L', np.nan)
        ])
        hml = high_ret - low_ret if not (np.isnan(high_ret) or np.isnan(low_ret)) else np.nan
        
        # ────────────────────────────────────────────────────────────
        # MKT (시장 수익률)
        # 전체 종목의 시가총액 가중평균 수익률
        # ────────────────────────────────────────────────────────────
        if daily_data['MarketCap'].sum() > 0:
            total_weights = daily_data['MarketCap'] / daily_data['MarketCap'].sum()
            mkt = (daily_data['Return'] * total_weights).sum()
        else:
            mkt = np.nan
        
        factor_returns.append({
            'Date': date,
            'MKT': mkt,
            'SMB': smb,
            'HML': hml
        })
    
    # ════════════════════════════════════════════════════════════════
    # 결과 정리
    # ════════════════════════════════════════════════════════════════
    factors_df = pd.DataFrame(factor_returns)
    factors_df['Date'] = pd.to_datetime(factors_df['Date'])
    factors_df = factors_df.set_index('Date').sort_index()
    
    # ────────────────────────────────────────────────────────────────
    # 무위험 수익률 (일별 환산)
    # (1 + r_annual)^(1/252) - 1
    # ────────────────────────────────────────────────────────────────
    rf_daily = (1 + RISK_FREE_RATE_ANNUAL) ** (1/252) - 1
    factors_df['RF'] = rf_daily
    
    # ────────────────────────────────────────────────────────────────
    # MKT-RF (시장 초과수익률)
    # ────────────────────────────────────────────────────────────────
    factors_df['MKT_RF'] = factors_df['MKT'] - factors_df['RF']
    
    return factors_df


# ==========================================
# [함수] 팩터 데이터 저장
# ==========================================

def save_factors(factors_df, filename="ff3_factors_korea.csv"):
    """
    📁 팩터 데이터 저장
    
    저장 형식: CSV
    - Date: 날짜 (인덱스)
    - MKT: 시장 수익률
    - SMB: 소형주 프리미엄
    - HML: 가치주 프리미엄
    - RF: 무위험 수익률 (일별)
    - MKT_RF: 시장 초과수익률
    """
    save_path = os.path.join(OUTPUT_DIR, filename)
    factors_df.to_csv(save_path)
    print(f"\n✅ 팩터 데이터 저장 완료: {save_path}")
    print(f"   - 기간: {factors_df.index.min()} ~ {factors_df.index.max()}")
    print(f"   - 관측치: {len(factors_df):,}개")
    return save_path


# ==========================================
# [메인] 실행
# ==========================================

if __name__ == '__main__':
    start_time = time.time()
    
    print("="*70)
    print("   Fama-French 3-Factor Model - 한국 시장 팩터 구축")
    print("   (Fama-French Original Methodology: Annual Rebalancing)")
    print("="*70)
    
    # ────────────────────────────────────────────────────────────────
    # 1. 데이터 로딩
    # ────────────────────────────────────────────────────────────────
    print("\n[Step 1] 주식 데이터 로딩...")
    stock_data = load_all_stocks()
    print(f"  -> 로딩 완료: {len(stock_data):,} 행")
    
    if stock_data.empty:
        print("❌ Error: 데이터 로딩 실패")
        exit(1)
    
    print(f"  -> 종목 수: {stock_data['Ticker'].nunique():,}개")
    print(f"  -> 기간: {stock_data['Date'].min()} ~ {stock_data['Date'].max()}")
    
    # ────────────────────────────────────────────────────────────────
    # 2. FF3 팩터 구축 (연간 리밸런싱)
    # ────────────────────────────────────────────────────────────────
    print("\n[Step 2] FF3 팩터 구축 (연간 리밸런싱)...")
    factors_df = construct_ff3_factors_annual(stock_data)
    
    # ────────────────────────────────────────────────────────────────
    # 3. 결과 저장
    # ────────────────────────────────────────────────────────────────
    print("\n[Step 3] 결과 저장...")
    save_factors(factors_df)
    
    # ────────────────────────────────────────────────────────────────
    # 4. 요약 통계
    # ────────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("   FF3 팩터 요약 통계 (일별 수익률, %)")
    print("="*70)
    
    summary = factors_df[['MKT_RF', 'SMB', 'HML']].describe() * 100
    print(summary.round(4))
    
    # ────────────────────────────────────────────────────────────────
    # 5. 팩터 간 상관관계
    # ────────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print("   팩터 간 상관관계")
    print("="*70)
    
    corr = factors_df[['MKT_RF', 'SMB', 'HML']].corr()
    print(corr.round(4))
    
    # ────────────────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    print(f"\n⏱ 총 소요시간: {elapsed/60:.1f}분")
    print("\n🎉 FF3 팩터 구축 완료 (Fama-French Original Methodology)!")
