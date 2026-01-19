"""
4_return_calculator.py - 수익률 계산
=====================================
이 파일은 일별 수익률과 포트폴리오별 가치가중 수익률을 계산합니다.
"""

import pandas as pd
import numpy as np


def calculate_daily_returns(df):
    """
    각 종목의 일별 수익률을 계산합니다.
    
    [왜 이 함수가 필요한가?]
    수익률은 FF3 분석의 핵심입니다.
    팩터 수익률, 포트폴리오 수익률 모두 개별 종목의 수익률에서 시작합니다.
    
    수익률 공식: (오늘 종가 - 어제 종가) / 어제 종가
    
    Parameters
    ----------
    df : DataFrame
        주식 데이터 (Date, Code, Close 컬럼 필요)
    
    Returns
    -------
    DataFrame
        Return 컬럼이 추가된 데이터프레임
    """
    
    df = df.copy()
    
    # ============================================================
    # 정렬
    # 
    # [왜 필요한가?]
    # pct_change()는 바로 이전 행과 비교합니다.
    # 날짜 순서가 뒤섞여 있으면 틀린 값이 계산됩니다.
    # 종목별로 따로 계산해야 하므로 Code도 함께 정렬합니다.
    # ============================================================
    df = df.sort_values(['Code', 'Date'])
    
    # ============================================================
    # 수익률 계산
    # 
    # pct_change(): 이전 행 대비 변화율 계산
    # 예: 100 → 110 → pct_change() = 0.10 (10%)
    # 
    # groupby('Code'): 종목별로 따로 계산
    # 삼성전자의 어제와 SK하이닉스의 오늘을 비교하면 안 되니까
    # ============================================================
    df['Return'] = df.groupby('Code')['Close'].pct_change()
    
    # ============================================================
    # 첫 날 수익률 제거
    # 
    # [왜 필요한가?]
    # 각 종목의 첫 거래일은 비교할 전날 데이터가 없어서
    # pct_change() 결과가 NaN(결측치)입니다.
    # 이런 행은 분석에서 제외합니다.
    # ============================================================
    df = df.dropna(subset=['Return'])
    
    # ============================================================
    # 이상치 제거
    # 
    # [왜 필요한가?]
    # 하루에 ±50% 이상 움직이는 것은 대부분 데이터 오류입니다.
    # 예: 액면분할, 데이터 입력 실수 등
    # 이런 극단값은 분석을 왜곡시킵니다.
    # ============================================================
    before_count = len(df)
    df = df[(df['Return'] > -0.5) & (df['Return'] < 0.5)]
    after_count = len(df)
    
    removed = before_count - after_count
    if removed > 0:
        print(f"   이상치 제거 (|수익률| > 50%): {removed:,}개")
    
    print(f"✅ 일별 수익률 계산 완료: {len(df):,}개")
    
    return df


def assign_portfolio_to_returns(return_df, portfolio_df):
    """
    각 날짜의 종목에 포트폴리오 정보를 할당합니다.
    
    [왜 이 함수가 필요한가?]
    6월에 분류한 포트폴리오를 7월부터 다음해 6월까지 유지해야 합니다.
    각 거래일의 종목이 어느 포트폴리오에 속하는지 연결합니다.
    
    예: 2020년 6월에 Small_Value로 분류된 삼성전자는
        2020년 7월 ~ 2021년 6월까지 Small_Value 포트폴리오에 속함
    
    Parameters
    ----------
    return_df : DataFrame
        일별 수익률 데이터
    portfolio_df : DataFrame
        6월 말 포트폴리오 분류 데이터
    
    Returns
    -------
    DataFrame
        Portfolio 정보가 추가된 수익률 데이터
    """
    
    return_df = return_df.copy()
    
    # ============================================================
    # 수익률 기간 할당
    # 
    # [왜 필요한가?]
    # t년 6월에 분류한 포트폴리오는 t년 7월 ~ t+1년 6월에 적용됩니다.
    # 따라서 각 날짜가 어느 연도의 포트폴리오에 해당하는지 계산합니다.
    # 
    # 로직:
    # - 7월~12월: 해당 연도의 6월 포트폴리오 사용 (Formation_Year = Year)
    # - 1월~6월: 전년도 6월 포트폴리오 사용 (Formation_Year = Year - 1)
    # ============================================================
    return_df['Year'] = return_df['Date'].dt.year
    return_df['Month'] = return_df['Date'].dt.month
    
    # Formation_Year: 포트폴리오가 형성된 연도
    return_df['Formation_Year'] = np.where(
        return_df['Month'] >= 7,  # 7월 이후면
        return_df['Year'],         # 같은 해 6월 포트폴리오
        return_df['Year'] - 1      # 1~6월이면 전년도 6월 포트폴리오
    )
    
    # ============================================================
    # 포트폴리오 정보 병합
    # 
    # [왜 필요한가?]
    # return_df의 각 행에 해당하는 포트폴리오 라벨을 붙입니다.
    # Code(종목코드)와 Formation_Year(포트폴리오 형성 연도)를 기준으로
    # portfolio_df에서 Portfolio 라벨을 가져옵니다.
    # ============================================================
    merged = pd.merge(
        return_df,
        portfolio_df[['Year', 'Code', 'Portfolio', 'MarketCap']],
        left_on=['Formation_Year', 'Code'],
        right_on=['Year', 'Code'],
        how='inner',
        suffixes=('', '_port')
    )
    
    # 불필요한 컬럼 제거
    if 'Year_port' in merged.columns:
        merged = merged.drop(columns=['Year_port'])
    
    print(f"✅ 포트폴리오 할당 완료: {len(merged):,}개")
    
    return merged


def calculate_portfolio_returns(df):
    """
    포트폴리오별 일별 가치가중 수익률을 계산합니다.
    
    [왜 이 함수가 필요한가?]
    SMB, HML 팩터는 포트폴리오 수익률의 차이로 계산됩니다.
    포트폴리오 수익률은 가치가중(value-weighted) 방식으로 계산합니다.
    
    가치가중이란?
    - 시가총액이 큰 종목에 더 높은 가중치
    - 현실의 투자 비중을 반영
    - 예: 삼성전자 10%, 작은 회사 0.1%
    
    동일가중(equal-weighted)과 비교:
    - 동일가중: 모든 종목에 같은 비중 (각 1%)
    - 가치가중: 시총 비례 비중 (삼성 10%, 작은 회사 0.1%)
    
    Parameters
    ----------
    df : DataFrame
        포트폴리오가 할당된 수익률 데이터
    
    Returns
    -------
    DataFrame
        날짜별, 포트폴리오별 가치가중 수익률
    """
    
    portfolio_returns = []
    
    # ============================================================
    # 날짜별, 포트폴리오별로 그룹화
    # 
    # [왜 필요한가?]
    # 각 날짜의 각 포트폴리오에 대해 하나의 수익률을 계산합니다.
    # 예: 2020-07-01의 Small_Value 포트폴리오 수익률
    # ============================================================
    grouped = df.groupby(['Date', 'Portfolio'])
    
    for (date, portfolio), group in grouped:
        
        # ============================================================
        # 가치가중 수익률 계산
        # 
        # 1) 전체 시가총액 계산
        # 2) 각 종목의 가중치 = 종목 시총 / 전체 시총
        # 3) 가치가중 수익률 = sum(가중치 × 수익률)
        # ============================================================
        total_mcap = group['MarketCap'].sum()
        
        if total_mcap > 0:
            weights = group['MarketCap'] / total_mcap
            vw_return = (weights * group['Return']).sum()
            
            portfolio_returns.append({
                'Date': date,
                'Portfolio': portfolio,
                'Return': vw_return
            })
    
    result = pd.DataFrame(portfolio_returns)
    
    print(f"\n✅ 포트폴리오 수익률 계산 완료")
    print(f"   총 {len(result):,}개 (날짜 × 포트폴리오)")
    
    return result


def calculate_all_returns(stock_df, portfolio_df):
    """
    전체 수익률 계산 과정을 한 번에 수행합니다.
    
    [왜 이 함수가 필요한가?]
    위의 개별 함수들을 순서대로 호출하는 편의 함수입니다.
    main.py에서 이 함수 하나만 호출하면 됩니다.
    
    Parameters
    ----------
    stock_df : DataFrame
        원본 주식 데이터 (정리 전)
    portfolio_df : DataFrame
        6월 말 포트폴리오 분류 데이터
    
    Returns
    -------
    DataFrame
        날짜별, 포트폴리오별 수익률
    """
    
    print("\n" + "="*60)
    print("📈 수익률 계산 시작")
    print("="*60)
    
    # 1. 일별 수익률 계산
    return_df = calculate_daily_returns(stock_df)
    
    # 2. 포트폴리오 할당
    return_df = assign_portfolio_to_returns(return_df, portfolio_df)
    
    # 3. 포트폴리오 수익률 계산
    portfolio_returns = calculate_portfolio_returns(return_df)
    
    print("\n" + "="*60)
    print("✅ 수익률 계산 완료")
    print(f"   기간: {portfolio_returns['Date'].min().date()} ~ {portfolio_returns['Date'].max().date()}")
    print("="*60)
    
    return portfolio_returns


# ============================================================
# 테스트용 실행 코드
# ============================================================
if __name__ == "__main__":
    
    from data_loader_1 import load_stock_data
    from data_cleaner_2 import clean_all_data
    from portfolio_builder_3 import build_portfolios
    
    # 데이터 불러오기 및 정리
    stock_df = load_stock_data("../krx_data_final/combined/ALL_STOCKS_HISTORY.parquet")
    clean_df = clean_all_data(stock_df)
    
    # 포트폴리오 분류
    portfolio_df = build_portfolios(clean_df)
    
    # 수익률 계산
    returns = calculate_all_returns(stock_df, portfolio_df)
    
    # 결과 확인
    print("\n포트폴리오 수익률 샘플:")
    print(returns.head(10))
