"""
3_portfolio_builder.py - 포트폴리오 분류
=========================================
이 파일은 매년 6월 기준으로 종목들을 6개 포트폴리오로 분류합니다.
Size(시가총액) × B/M(장부가/시가) = 2 × 3 = 6개 포트폴리오
"""

import pandas as pd
import numpy as np


def get_june_end_data(df):
    """
    매년 6월 마지막 거래일 데이터만 추출합니다.
    
    [왜 이 함수가 필요한가?]
    FF3 모델에서는 매년 6월 말에 포트폴리오를 재구성합니다.
    왜 6월인가?
    1) 미국 기준: 대부분 기업의 회계연도가 12월 말 종료
    2) 재무제표가 공시되는 데 약 6개월 소요
    3) 따라서 6월이면 전년도 재무정보가 충분히 반영됨
    
    한국도 12월 결산 법인이 대부분이므로 같은 기준을 적용합니다.
    
    Parameters
    ----------
    df : DataFrame
        정리된 주식 데이터
    
    Returns
    -------
    DataFrame
        6월 말 데이터만 포함된 데이터프레임
    """
    
    df = df.copy()
    
    # ============================================================
    # 연도와 월 컬럼 추가
    # 
    # df['Date'].dt.year는 날짜에서 연도만 추출합니다.
    # 예: 2020-06-30 → 2020
    # ============================================================
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    
    # ============================================================
    # 6월 데이터만 선택
    # ============================================================
    june_df = df[df['Month'] == 6].copy()
    
    # ============================================================
    # 각 연도-종목별로 마지막 거래일만 선택
    # 
    # [왜 필요한가?]
    # 6월에는 여러 날의 데이터가 있지만, 포트폴리오 구성에는
    # 6월 마지막 거래일 기준 데이터만 필요합니다.
    # 
    # groupby(['Year', 'Code']).last()는:
    # 연도와 종목코드로 그룹을 만들고, 각 그룹의 마지막 행만 선택합니다.
    # ============================================================
    june_end = june_df.groupby(['Year', 'Code']).last().reset_index()
    
    print(f"✅ 6월 말 데이터 추출 완료")
    print(f"   연도 수: {june_end['Year'].nunique()}")
    print(f"   연도별 평균 종목 수: {len(june_end) / june_end['Year'].nunique():.0f}")
    
    return june_end


def classify_size_group(june_df):
    """
    시가총액 기준으로 Small/Big 그룹을 분류합니다.
    
    [왜 이 함수가 필요한가?]
    FF3의 SMB 팩터는 소형주와 대형주의 수익률 차이입니다.
    분류 기준: 시가총액 중앙값(median)
    - 중앙값 이하 = Small
    - 중앙값 초과 = Big
    
    Parameters
    ----------
    june_df : DataFrame
        6월 말 데이터
    
    Returns
    -------
    DataFrame
        Size_Group 컬럼이 추가된 데이터프레임
    """
    
    df = june_df.copy()
    
    # ============================================================
    # 연도별로 분류해야 하는 이유
    # 
    # 시가총액의 중앙값은 매년 다릅니다.
    # 2015년과 2023년의 중앙값이 같을 수 없으므로
    # 연도별로 따로 분류해야 합니다.
    # ============================================================
    all_results = []
    
    for year in df['Year'].unique():
        year_df = df[df['Year'] == year].copy()
        
        # ============================================================
        # 중앙값 계산
        # 
        # median(): 데이터를 크기순 정렬했을 때 정중앙의 값
        # 평균(mean)보다 이상치에 덜 민감합니다.
        # ============================================================
        median_mcap = year_df['MarketCap'].median()
        
        # ============================================================
        # np.where(조건, True일때 값, False일때 값)
        # 
        # 중앙값 이하면 'Small', 초과면 'Big'
        # ============================================================
        year_df['Size_Group'] = np.where(
            year_df['MarketCap'] <= median_mcap,
            'Small',
            'Big'
        )
        
        all_results.append(year_df)
    
    result = pd.concat(all_results, ignore_index=True)
    
    # 분류 결과 확인
    size_counts = result.groupby('Size_Group')['Code'].count()
    print(f"\n✅ Size 분류 완료")
    print(f"   Small: {size_counts.get('Small', 0):,}개")
    print(f"   Big: {size_counts.get('Big', 0):,}개")
    
    return result


def classify_bm_group(df):
    """
    B/M 비율 기준으로 Growth/Neutral/Value 그룹을 분류합니다.
    
    [왜 이 함수가 필요한가?]
    FF3의 HML 팩터는 가치주와 성장주의 수익률 차이입니다.
    분류 기준: B/M의 30%, 70% 백분위
    - 하위 30% = Growth (성장주, 고평가)
    - 중간 40% = Neutral (중립)
    - 상위 30% = Value (가치주, 저평가)
    
    Parameters
    ----------
    df : DataFrame
        Size_Group이 포함된 데이터프레임
    
    Returns
    -------
    DataFrame
        BM_Group 컬럼이 추가된 데이터프레임
    """
    
    df = df.copy()
    all_results = []
    
    for year in df['Year'].unique():
        year_df = df[df['Year'] == year].copy()
        
        # ============================================================
        # 30%, 70% 백분위 계산
        # 
        # quantile(0.30): 하위 30% 지점의 값
        # quantile(0.70): 하위 70% 지점의 값 = 상위 30% 경계
        # ============================================================
        bm_30 = year_df['BM_Ratio'].quantile(0.30)
        bm_70 = year_df['BM_Ratio'].quantile(0.70)
        
        # ============================================================
        # 조건에 따른 분류
        # 
        # B/M이 낮으면: 주가 대비 장부가치가 낮음 = 고평가 = Growth
        # B/M이 높으면: 주가 대비 장부가치가 높음 = 저평가 = Value
        # ============================================================
        def classify_bm(bm_ratio):
            if bm_ratio <= bm_30:
                return 'Growth'
            elif bm_ratio <= bm_70:
                return 'Neutral'
            else:
                return 'Value'
        
        year_df['BM_Group'] = year_df['BM_Ratio'].apply(classify_bm)
        all_results.append(year_df)
    
    result = pd.concat(all_results, ignore_index=True)
    
    # 분류 결과 확인
    bm_counts = result.groupby('BM_Group')['Code'].count()
    print(f"\n✅ B/M 분류 완료")
    print(f"   Growth (하위 30%): {bm_counts.get('Growth', 0):,}개")
    print(f"   Neutral (중간 40%): {bm_counts.get('Neutral', 0):,}개")
    print(f"   Value (상위 30%): {bm_counts.get('Value', 0):,}개")
    
    return result


def create_portfolio_label(df):
    """
    Size_Group과 BM_Group을 합쳐서 6개 포트폴리오 라벨을 만듭니다.
    
    [왜 이 함수가 필요한가?]
    Size와 B/M을 조합하면 6개 포트폴리오가 만들어집니다:
    - Small_Growth, Small_Neutral, Small_Value
    - Big_Growth, Big_Neutral, Big_Value
    
    이 라벨을 기준으로 SMB, HML 팩터를 계산합니다.
    
    Parameters
    ----------
    df : DataFrame
        Size_Group, BM_Group이 포함된 데이터프레임
    
    Returns
    -------
    DataFrame
        Portfolio 컬럼이 추가된 데이터프레임
    """
    
    df = df.copy()
    
    # ============================================================
    # 문자열 결합으로 포트폴리오 라벨 생성
    # 
    # 예: 'Small' + '_' + 'Value' = 'Small_Value'
    # ============================================================
    df['Portfolio'] = df['Size_Group'] + '_' + df['BM_Group']
    
    # 포트폴리오별 종목 수 출력
    print("\n✅ 6개 포트폴리오 생성 완료")
    print("\n   연도별 평균 종목 수:")
    
    portfolio_counts = df.groupby('Portfolio')['Code'].count()
    num_years = df['Year'].nunique()
    
    for portfolio in ['Small_Growth', 'Small_Neutral', 'Small_Value',
                      'Big_Growth', 'Big_Neutral', 'Big_Value']:
        avg_count = portfolio_counts.get(portfolio, 0) / num_years
        print(f"   {portfolio}: {avg_count:.0f}개")
    
    return df


def build_portfolios(df):
    """
    전체 포트폴리오 분류 과정을 한 번에 수행합니다.
    
    [왜 이 함수가 필요한가?]
    위의 개별 함수들을 순서대로 호출하는 편의 함수입니다.
    main.py에서 이 함수 하나만 호출하면 됩니다.
    
    Parameters
    ----------
    df : DataFrame
        정리된 주식 데이터
    
    Returns
    -------
    DataFrame
        Portfolio 라벨이 포함된 6월 말 데이터프레임
    """
    
    print("\n" + "="*60)
    print("📊 포트폴리오 분류 시작")
    print("="*60)
    
    # 1. 6월 말 데이터 추출
    june_df = get_june_end_data(df)
    
    # 2. Size 분류
    june_df = classify_size_group(june_df)
    
    # 3. B/M 분류
    june_df = classify_bm_group(june_df)
    
    # 4. 포트폴리오 라벨 생성
    june_df = create_portfolio_label(june_df)
    
    print("\n" + "="*60)
    print("✅ 포트폴리오 분류 완료")
    print(f"   총 {len(june_df):,}개 종목-연도 조합")
    print("="*60)
    
    return june_df


# ============================================================
# 테스트용 실행 코드
# ============================================================
if __name__ == "__main__":
    
    from data_loader_1 import load_stock_data
    from data_cleaner_2 import clean_all_data
    
    # 데이터 불러오기 및 정리
    df = load_stock_data("../krx_data_final/combined/ALL_STOCKS_HISTORY.parquet")
    df = clean_all_data(df)
    
    # 포트폴리오 분류
    portfolio_df = build_portfolios(df)
    
    # 결과 확인
    print("\n포트폴리오 데이터 샘플:")
    print(portfolio_df[['Year', 'Code', 'MarketCap', 'BM_Ratio', 'Size_Group', 'BM_Group', 'Portfolio']].head(10))
