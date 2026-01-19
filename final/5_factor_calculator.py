"""
5_factor_calculator.py - SMB, HML, MKT 팩터 계산
=================================================
이 파일은 Fama-French 3-Factor를 계산합니다.
- SMB: Small Minus Big (소형주 - 대형주)
- HML: High Minus Low (가치주 - 성장주)
- MKT: Market Risk Premium (시장 초과수익률)
"""

import pandas as pd
import numpy as np


# ============================================================
# 무위험 수익률 (Rf) 설정
# 
# [왜 변수로 분리하는가?]
# 무위험 수익률은 분석 목적에 따라 변경할 수 있어야 합니다.
# - 0으로 설정: 시장 수익률 자체만 분석
# - 실제 값 사용: CD금리, 국고채 수익률 등
# 
# 연율 기준입니다. 예: 0.02 = 연 2%
# ============================================================
RF_ANNUAL = 0.0  # 기본값: 0 (사용자가 변경 가능)


def set_risk_free_rate(annual_rate):
    """
    무위험 수익률을 설정합니다.
    
    [왜 이 함수가 필요한가?]
    전역 변수를 직접 수정하는 것보다 함수를 통해 변경하는 것이
    더 명확하고 안전합니다.
    
    Parameters
    ----------
    annual_rate : float
        연율 무위험 수익률 (예: 0.02 = 2%)
    """
    global RF_ANNUAL
    RF_ANNUAL = annual_rate
    print(f"✅ 무위험 수익률 설정: {annual_rate*100:.2f}% (연율)")


def get_daily_rf():
    """
    일별 무위험 수익률을 계산합니다.
    
    [왜 이 함수가 필요한가?]
    연율을 일별로 변환해야 일별 수익률과 비교할 수 있습니다.
    
    공식: (1 + 연율)^(1/252) - 1
    252는 1년의 거래일 수입니다.
    
    Returns
    -------
    float
        일별 무위험 수익률
    """
    return (1 + RF_ANNUAL) ** (1/252) - 1


def calculate_smb(portfolio_returns):
    """
    SMB (Small Minus Big) 팩터를 계산합니다.
    
    [왜 이 함수가 필요한가?]
    SMB는 소형주와 대형주의 수익률 차이를 측정합니다.
    양수면 소형주가 대형주보다 수익률이 높았다는 의미입니다.
    
    공식 (이미지 기준):
    SMB = 1/3 × (Small_Value + Small_Neutral + Small_Growth)
        - 1/3 × (Big_Value + Big_Neutral + Big_Growth)
    
    Parameters
    ----------
    portfolio_returns : DataFrame
        날짜별, 포트폴리오별 수익률 (Date, Portfolio, Return)
    
    Returns
    -------
    DataFrame
        날짜별 SMB 값 (Date, SMB)
    """
    
    # ============================================================
    # 피벗 테이블 생성
    # 
    # [왜 필요한가?]
    # 원본: Date, Portfolio, Return (긴 형태)
    # 변환: Date를 행, Portfolio를 열로 (넓은 형태)
    # 
    # 이렇게 해야 Small_Value + Small_Neutral 같은 계산이 쉽습니다.
    # ============================================================
    pivot = portfolio_returns.pivot_table(
        index='Date',
        columns='Portfolio',
        values='Return'
    )
    
    # ============================================================
    # SMB 계산
    # 
    # Small 3개 평균 - Big 3개 평균
    # ============================================================
    small_avg = (
        pivot['Small_Value'] + 
        pivot['Small_Neutral'] + 
        pivot['Small_Growth']
    ) / 3
    
    big_avg = (
        pivot['Big_Value'] + 
        pivot['Big_Neutral'] + 
        pivot['Big_Growth']
    ) / 3
    
    smb = small_avg - big_avg
    
    result = pd.DataFrame({
        'Date': smb.index,
        'SMB': smb.values
    })
    
    print(f"✅ SMB 팩터 계산 완료")
    print(f"   평균: {smb.mean()*100:.4f}% (일별)")
    print(f"   표준편차: {smb.std()*100:.4f}% (일별)")
    
    return result


def calculate_hml(portfolio_returns):
    """
    HML (High Minus Low) 팩터를 계산합니다.
    
    [왜 이 함수가 필요한가?]
    HML은 가치주와 성장주의 수익률 차이를 측정합니다.
    양수면 가치주가 성장주보다 수익률이 높았다는 의미입니다.
    
    공식 (이미지 기준):
    HML = 1/2 × (Small_Value + Big_Value)
        - 1/2 × (Small_Growth + Big_Growth)
    
    Parameters
    ----------
    portfolio_returns : DataFrame
        날짜별, 포트폴리오별 수익률
    
    Returns
    -------
    DataFrame
        날짜별 HML 값 (Date, HML)
    """
    
    pivot = portfolio_returns.pivot_table(
        index='Date',
        columns='Portfolio',
        values='Return'
    )
    
    # ============================================================
    # HML 계산
    # 
    # Value 2개 평균 - Growth 2개 평균
    # ============================================================
    value_avg = (pivot['Small_Value'] + pivot['Big_Value']) / 2
    growth_avg = (pivot['Small_Growth'] + pivot['Big_Growth']) / 2
    
    hml = value_avg - growth_avg
    
    result = pd.DataFrame({
        'Date': hml.index,
        'HML': hml.values
    })
    
    print(f"\n✅ HML 팩터 계산 완료")
    print(f"   평균: {hml.mean()*100:.4f}% (일별)")
    print(f"   표준편차: {hml.std()*100:.4f}% (일별)")
    
    return result


def calculate_mkt(kospi_df):
    """
    MKT (Market Risk Premium) 팩터를 계산합니다.
    
    [왜 이 함수가 필요한가?]
    MKT는 시장 초과수익률입니다.
    시장 전체 수익률에서 무위험 수익률을 뺀 값입니다.
    
    공식: MKT = Rm - Rf
    - Rm: 시장 수익률 (KOSPI200 수익률)
    - Rf: 무위험 수익률 (기본값 0)
    
    Parameters
    ----------
    kospi_df : DataFrame
        KOSPI200 지수 데이터 (Date, KOSPI200)
    
    Returns
    -------
    DataFrame
        날짜별 MKT 값 (Date, MKT, Market_Return, RF_Daily)
    """
    
    df = kospi_df.copy()
    df = df.sort_values('Date')
    
    # ============================================================
    # 시장 수익률 계산
    # 
    # KOSPI200 지수의 일별 변화율
    # ============================================================
    df['Market_Return'] = df['KOSPI200'].pct_change()
    
    # 첫 날 제거 (비교 대상 없음)
    df = df.dropna(subset=['Market_Return'])
    
    # ============================================================
    # MKT = 시장 수익률 - 무위험 수익률
    # ============================================================
    rf_daily = get_daily_rf()
    df['RF_Daily'] = rf_daily
    df['MKT'] = df['Market_Return'] - rf_daily
    
    result = df[['Date', 'MKT', 'Market_Return', 'RF_Daily']].copy()
    
    print(f"\n✅ MKT 팩터 계산 완료")
    print(f"   무위험 수익률: {rf_daily*100:.4f}% (일별)")
    print(f"   시장 평균 수익률: {result['Market_Return'].mean()*100:.4f}% (일별)")
    print(f"   MKT 평균: {result['MKT'].mean()*100:.4f}% (일별)")
    
    return result


def combine_factors(smb_df, hml_df, mkt_df):
    """
    모든 팩터를 하나의 데이터프레임으로 합칩니다.
    
    [왜 이 함수가 필요한가?]
    회귀분석을 위해서는 모든 팩터가 한 테이블에 있어야 합니다.
    날짜를 기준으로 SMB, HML, MKT를 합칩니다.
    
    Parameters
    ----------
    smb_df : DataFrame
        SMB 팩터
    hml_df : DataFrame
        HML 팩터
    mkt_df : DataFrame
        MKT 팩터
    
    Returns
    -------
    DataFrame
        모든 팩터가 합쳐진 데이터프레임
    """
    
    # ============================================================
    # merge: 두 데이터프레임을 특정 컬럼 기준으로 합침
    # 
    # on='Date': Date 컬럼이 같은 행끼리 합침
    # how='inner': 양쪽에 모두 있는 날짜만 남김
    # ============================================================
    factors = pd.merge(smb_df, hml_df, on='Date', how='inner')
    factors = pd.merge(factors, mkt_df, on='Date', how='inner')
    
    print(f"\n✅ 팩터 데이터 병합 완료")
    print(f"   총 {len(factors):,}일")
    print(f"   기간: {factors['Date'].min().date()} ~ {factors['Date'].max().date()}")
    
    return factors


def calculate_all_factors(portfolio_returns, kospi_df):
    """
    모든 팩터 계산을 한 번에 수행합니다.
    
    [왜 이 함수가 필요한가?]
    위의 개별 함수들을 순서대로 호출하는 편의 함수입니다.
    main.py에서 이 함수 하나만 호출하면 됩니다.
    
    Parameters
    ----------
    portfolio_returns : DataFrame
        포트폴리오별 수익률
    kospi_df : DataFrame
        KOSPI200 지수 데이터
    
    Returns
    -------
    DataFrame
        모든 팩터가 포함된 데이터프레임
    """
    
    print("\n" + "="*60)
    print("📐 팩터 계산 시작")
    print(f"   Rf (무위험 수익률): {RF_ANNUAL*100:.2f}% (연율)")
    print("="*60)
    
    # 개별 팩터 계산
    smb_df = calculate_smb(portfolio_returns)
    hml_df = calculate_hml(portfolio_returns)
    mkt_df = calculate_mkt(kospi_df)
    
    # 팩터 합치기
    factors = combine_factors(smb_df, hml_df, mkt_df)
    
    print("\n" + "="*60)
    print("✅ 팩터 계산 완료")
    print("="*60)
    
    return factors


# ============================================================
# 테스트용 실행 코드
# ============================================================
if __name__ == "__main__":
    
    # 샘플 데이터로 테스트
    # (실제로는 앞 단계의 결과를 사용)
    
    # 무위험 수익률 설정 테스트
    set_risk_free_rate(0.02)  # 2%
    print(f"일별 Rf: {get_daily_rf()*100:.4f}%")
    
    # 다시 0으로 설정
    set_risk_free_rate(0.0)
