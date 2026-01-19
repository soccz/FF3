"""
2_data_cleaner.py - 데이터 정리 및 필터링
==========================================
이 파일은 분석에 적합하지 않은 데이터를 제거하고,
필요한 변수(B/M 비율)를 계산합니다.
"""

import pandas as pd
import numpy as np


def filter_by_price(df, min_price=1000):
    """
    종가가 기준 미만인 종목을 제거합니다.
    
    [왜 이 함수가 필요한가?]
    종가가 너무 낮은 종목(동전주)은 문제가 있습니다:
    1) 100원 → 200원 = 100% 수익률 (비현실적으로 높음)
    2) 거래량이 적어서 가격 조작에 취약
    3) 재무 상태가 좋지 않은 기업이 많음
    
    따라서 1,000원 미만 종목은 분석에서 제외합니다.
    
    Parameters
    ----------
    df : DataFrame
        주식 데이터
    min_price : int
        최소 가격 기준 (기본값: 1000원)
    
    Returns
    -------
    DataFrame
        필터링된 데이터프레임
    """
    
    before_count = len(df)
    
    # ============================================================
    # 종가 기준 필터링
    # 
    # df['Close'] >= min_price 는 True/False 시리즈를 만듭니다.
    # df[조건] 형태로 쓰면 True인 행만 남깁니다.
    # ============================================================
    df = df[df['Close'] >= min_price].copy()
    
    after_count = len(df)
    removed = before_count - after_count
    
    print(f"✅ 가격 필터링 (>= {min_price:,}원)")
    print(f"   제거: {removed:,}개 ({removed/before_count*100:.2f}%)")
    print(f"   남음: {after_count:,}개")
    
    return df


def filter_by_market_cap(df, bottom_percentile=30):
    """
    시가총액 하위 n%를 제거합니다.
    
    [왜 이 함수가 필요한가?]
    시가총액이 너무 작은 종목은:
    1) 유동성이 낮아 가격이 왜곡될 수 있음
    2) 한 두 거래로 가격이 크게 변동
    3) 분석 결과에 노이즈를 추가
    
    FF3 방법론에서는 하위 30%를 제외하는 것이 일반적입니다.
    
    Parameters
    ----------
    df : DataFrame
        주식 데이터 (MarketCap 컬럼 필요)
    bottom_percentile : int
        제외할 하위 백분위 (기본값: 30)
    
    Returns
    -------
    DataFrame
        필터링된 데이터프레임
    """
    
    before_count = len(df)
    filtered_dfs = []
    
    # ============================================================
    # 연도별로 필터링해야 하는 이유
    # 
    # [왜 필요한가?]
    # 시가총액의 분포는 매년 다릅니다.
    # 2015년의 하위 30%와 2023년의 하위 30%는 다른 금액입니다.
    # 따라서 연도별로 따로 계산해야 합니다.
    # ============================================================
    for year in df['Date'].dt.year.unique():
        year_df = df[df['Date'].dt.year == year].copy()
        
        # ============================================================
        # quantile(0.30) = 하위 30% 지점의 값
        # 
        # 예: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]에서
        # quantile(0.30) = 3 (하위 30% 지점)
        # ============================================================
        threshold = year_df['MarketCap'].quantile(bottom_percentile / 100)
        
        # 기준값 이상만 남김
        year_df = year_df[year_df['MarketCap'] >= threshold]
        filtered_dfs.append(year_df)
    
    # ============================================================
    # 연도별로 나눈 데이터프레임들을 다시 합침
    # 
    # concat: 여러 데이터프레임을 세로로 이어붙임
    # ignore_index=True: 인덱스를 0부터 다시 매김
    # ============================================================
    df = pd.concat(filtered_dfs, ignore_index=True)
    
    after_count = len(df)
    removed = before_count - after_count
    
    print(f"\n✅ 시가총액 필터링 (하위 {bottom_percentile}% 제외)")
    print(f"   제거: {removed:,}개 ({removed/before_count*100:.2f}%)")
    print(f"   남음: {after_count:,}개")
    
    return df


def remove_missing_values(df, required_columns=None):
    """
    필수 컬럼에 결측치가 있는 행을 제거합니다.
    
    [왜 이 함수가 필요한가?]
    결측치(NaN)가 있으면 계산이 불가능합니다.
    예: 5 + NaN = NaN
    따라서 분석에 필요한 컬럼에 결측치가 있으면 해당 행을 제거합니다.
    
    Parameters
    ----------
    df : DataFrame
        주식 데이터
    required_columns : list
        결측치가 없어야 하는 컬럼 목록
    
    Returns
    -------
    DataFrame
        결측치가 제거된 데이터프레임
    """
    
    if required_columns is None:
        # 기본적으로 분석에 필수인 컬럼들
        required_columns = ['Date', 'Code', 'Close', 'MarketCap', 'PBR']
    
    before_count = len(df)
    
    # ============================================================
    # dropna: 결측치가 있는 행 제거
    # subset: 이 컬럼들만 확인
    # ============================================================
    df = df.dropna(subset=required_columns).copy()
    
    after_count = len(df)
    removed = before_count - after_count
    
    print(f"\n✅ 결측치 제거 (필수 컬럼: {required_columns})")
    print(f"   제거: {removed:,}개")
    print(f"   남음: {after_count:,}개")
    
    return df


def calculate_bm_ratio(df):
    """
    Book-to-Market(B/M) 비율을 계산합니다.
    
    [왜 이 함수가 필요한가?]
    FF3 모델에서 HML 팩터는 B/M 비율을 기준으로 종목을 분류합니다.
    - 높은 B/M = 가치주 (Value)
    - 낮은 B/M = 성장주 (Growth)
    
    B/M = Book Value / Market Value
        = 1 / PBR (Price-to-Book Ratio)
    
    Parameters
    ----------
    df : DataFrame
        주식 데이터 (PBR 또는 BPS, MarketCap 컬럼 필요)
    
    Returns
    -------
    DataFrame
        BM_Ratio 컬럼이 추가된 데이터프레임
    """
    
    df = df.copy()
    
    # ============================================================
    # B/M 계산 방법 1: PBR이 있으면 역수 사용
    # 
    # PBR = Price / Book = Market Value / Book Value
    # 따라서 1/PBR = Book Value / Market Value = B/M
    # ============================================================
    if 'PBR' in df.columns:
        # PBR이 0이거나 음수면 문제가 생기므로 양수만 사용
        df = df[df['PBR'] > 0].copy()
        df['BM_Ratio'] = 1 / df['PBR']
        print("\n✅ B/M 비율 계산 완료 (1/PBR 사용)")
    
    # ============================================================
    # B/M 계산 방법 2: BPS와 MarketCap이 있으면 직접 계산
    # 
    # BPS = Book value Per Share = 주당 순자산
    # MarketCap = 시가총액 = 주가 × 발행주식수
    # 
    # 이 경우 BPS × 발행주식수 = 총 Book Value
    # 하지만 발행주식수가 없으므로, 비율로는 BPS/Close를 사용
    # ============================================================
    elif 'BPS' in df.columns and 'Close' in df.columns:
        df = df[df['Close'] > 0].copy()
        df['BM_Ratio'] = df['BPS'] / df['Close']
        print("\n✅ B/M 비율 계산 완료 (BPS/Close 사용)")
    
    else:
        raise ValueError("B/M 계산에 필요한 컬럼이 없습니다 (PBR 또는 BPS 필요)")
    
    # ============================================================
    # 음수 B/M 제거
    # 
    # [왜 필요한가?]
    # B/M이 음수 = 자본잠식 (부채가 자산보다 많음)
    # 이런 종목은 정상적인 분석 대상이 아닙니다.
    # ============================================================
    negative_count = len(df[df['BM_Ratio'] <= 0])
    df = df[df['BM_Ratio'] > 0].copy()
    
    if negative_count > 0:
        print(f"   음수/0 B/M 제거: {negative_count:,}개")
    
    print(f"   최종 데이터: {len(df):,}개")
    
    return df


def clean_all_data(df, min_price=1000, bottom_percentile=30):
    """
    모든 정리/필터링 과정을 한 번에 수행합니다.
    
    [왜 이 함수가 필요한가?]
    위의 개별 함수들을 순서대로 호출하는 편의 함수입니다.
    main.py에서 이 함수 하나만 호출하면 됩니다.
    
    Parameters
    ----------
    df : DataFrame
        원본 주식 데이터
    min_price : int
        최소 가격 기준
    bottom_percentile : int
        제외할 시가총액 하위 백분위
    
    Returns
    -------
    DataFrame
        정리가 완료된 데이터프레임
    """
    
    print("\n" + "="*60)
    print("🧹 데이터 정리 시작")
    print("="*60)
    
    original_count = len(df)
    
    # 순서대로 필터링 적용
    df = remove_missing_values(df)
    df = filter_by_price(df, min_price)
    df = filter_by_market_cap(df, bottom_percentile)
    df = calculate_bm_ratio(df)
    
    final_count = len(df)
    
    print("\n" + "="*60)
    print(f"✅ 데이터 정리 완료")
    print(f"   원본: {original_count:,}개")
    print(f"   최종: {final_count:,}개")
    print(f"   제거율: {(1 - final_count/original_count)*100:.2f}%")
    print("="*60)
    
    return df


# ============================================================
# 테스트용 실행 코드
# ============================================================
if __name__ == "__main__":
    
    # 1_data_loader에서 함수 가져오기
    from data_loader_1 import load_stock_data
    
    # 데이터 불러오기
    STOCK_DATA_PATH = "../krx_data_final/combined/ALL_STOCKS_HISTORY.parquet"
    df = load_stock_data(STOCK_DATA_PATH)
    
    # 데이터 정리
    clean_df = clean_all_data(df, min_price=1000, bottom_percentile=30)
    
    # 결과 확인
    print("\n정리된 데이터 샘플:")
    print(clean_df.head())
