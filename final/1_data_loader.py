"""
1_data_loader.py - 데이터 불러오기
=====================================
이 파일은 FF3 분석에 필요한 데이터를 불러오는 역할을 합니다.
"""

import pandas as pd
import os


def load_stock_data(file_path):
    """
    주식 데이터를 불러옵니다.
    
    [왜 이 함수가 필요한가?]
    분석의 시작점입니다. 모든 계산은 데이터가 있어야 가능하므로,
    데이터를 안전하게 불러오고 기본 정보를 확인하는 것이 첫 단계입니다.
    
    Parameters
    ----------
    file_path : str
        parquet 또는 csv 파일 경로
    
    Returns
    -------
    DataFrame
        불러온 데이터프레임
    """
    
    # ============================================================
    # 파일 존재 여부 확인
    # 
    # [왜 필요한가?]
    # 파일이 없으면 이후 코드가 전부 에러가 납니다.
    # 미리 확인해서 명확한 에러 메시지를 주는 것이 디버깅에 도움됩니다.
    # ============================================================
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {file_path}")
    
    # ============================================================
    # 파일 확장자에 따라 다르게 읽기
    # 
    # [왜 필요한가?]
    # parquet과 csv는 다른 형식이므로 다른 함수로 읽어야 합니다.
    # parquet: 압축된 컬럼 기반 형식 (빠름)
    # csv: 텍스트 기반 형식 (호환성 좋음)
    # ============================================================
    if file_path.endswith('.parquet'):
        df = pd.read_parquet(file_path)
    elif file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    else:
        raise ValueError(f"지원하지 않는 파일 형식: {file_path}")
    
    # ============================================================
    # 날짜 컬럼을 datetime 형식으로 변환
    # 
    # [왜 필요한가?]
    # 문자열 '2020-01-01'과 datetime 2020-01-01은 다릅니다.
    # datetime으로 변환해야 날짜 비교, 월 추출 등이 가능합니다.
    # 예: df[df['Date'].dt.month == 6]  # 6월만 추출
    # ============================================================
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
    
    print(f"✅ 데이터 로드 완료: {file_path}")
    print(f"   행 수: {len(df):,}개")
    print(f"   컬럼: {list(df.columns)}")
    
    return df


def load_kospi200_data(file_path):
    """
    KOSPI200 지수 데이터를 불러옵니다.
    
    [왜 이 함수가 필요한가?]
    시장 수익률(Rm)을 계산하려면 KOSPI200 지수가 필요합니다.
    개별 주식 데이터와 별도로 관리합니다.
    
    Parameters
    ----------
    file_path : str
        KOSPI200.csv 파일 경로
    
    Returns
    -------
    DataFrame
        Date, KOSPI200 컬럼을 가진 데이터프레임
    """
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {file_path}")
    
    df = pd.read_csv(file_path)
    
    # ============================================================
    # 날짜 컬럼 변환
    # 
    # [왜 필요한가?]
    # 나중에 주식 데이터와 날짜로 합칠(merge) 때 형식이 일치해야 합니다.
    # ============================================================
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
    
    print(f"✅ KOSPI200 로드 완료: {file_path}")
    print(f"   기간: {df['Date'].min()} ~ {df['Date'].max()}")
    
    return df


def print_data_summary(stock_df, kospi_df):
    """
    불러온 데이터의 요약 정보를 출력합니다.
    
    [왜 이 함수가 필요한가?]
    데이터가 제대로 불러와졌는지 확인하는 용도입니다.
    분석 전에 데이터 상태를 파악해야 오류를 예방할 수 있습니다.
    
    Parameters
    ----------
    stock_df : DataFrame
        주식 데이터
    kospi_df : DataFrame
        KOSPI200 데이터
    """
    
    print("\n" + "="*60)
    print("📊 데이터 요약")
    print("="*60)
    
    # ============================================================
    # 주식 데이터 요약
    # ============================================================
    print("\n[주식 데이터]")
    print(f"  총 행 수: {len(stock_df):,}")
    print(f"  종목 수: {stock_df['Code'].nunique():,}")
    print(f"  기간: {stock_df['Date'].min().date()} ~ {stock_df['Date'].max().date()}")
    print(f"  컬럼: {list(stock_df.columns)}")
    
    # ============================================================
    # 결측치 확인
    # 
    # [왜 필요한가?]
    # 결측치(NaN)가 많으면 분석에 문제가 생깁니다.
    # 미리 확인해서 어떤 컬럼에 결측치가 있는지 파악합니다.
    # ============================================================
    print("\n  결측치 현황:")
    for col in stock_df.columns:
        null_count = stock_df[col].isnull().sum()
        if null_count > 0:
            print(f"    {col}: {null_count:,}개 ({null_count/len(stock_df)*100:.2f}%)")
    
    # ============================================================
    # KOSPI200 데이터 요약
    # ============================================================
    print("\n[KOSPI200 데이터]")
    print(f"  총 행 수: {len(kospi_df):,}")
    print(f"  기간: {kospi_df['Date'].min().date()} ~ {kospi_df['Date'].max().date()}")
    
    print("\n" + "="*60)


# ============================================================
# 테스트용 실행 코드
# 
# [왜 필요한가?]
# 이 파일만 단독으로 실행해서 데이터가 잘 불러와지는지 
# 테스트할 수 있습니다.
# 
# if __name__ == "__main__": 이란?
# → 이 파일을 직접 실행할 때만 아래 코드가 실행됩니다.
# → 다른 파일에서 import할 때는 실행되지 않습니다.
# ============================================================
if __name__ == "__main__":
    
    # 데이터 경로 설정
    # 상위 폴더(FF3)의 krx_data_final 폴더에 있습니다
    STOCK_DATA_PATH = "../krx_data_final/combined/ALL_STOCKS_HISTORY.parquet"
    KOSPI_DATA_PATH = "../krx_data_final/index/KOSPI200.csv"
    
    # 데이터 불러오기
    stock_df = load_stock_data(STOCK_DATA_PATH)
    kospi_df = load_kospi200_data(KOSPI_DATA_PATH)
    
    # 요약 출력
    print_data_summary(stock_df, kospi_df)
