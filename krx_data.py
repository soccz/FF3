# -*- coding: utf-8 -*-
import os
import time
import glob
import pandas as pd
import multiprocessing
from datetime import datetime
from tqdm import tqdm
from pykrx import stock
import random

# ==========================================
# [설정] 저장 경로 및 기간
# ==========================================
# 1995년 5월 2일부터 오늘까지 (약 30년)
# KRX 정보데이터시스템에서 제공하는 데이터 최대 범위
START_DATE = "19950502"
END_DATE = datetime.today().strftime("%Y%m%d")

BASE_DIR = "./krx_data_final"
INDEX_DIR = os.path.join(BASE_DIR, "index")      # 지수 저장 폴더
STOCK_DIR = os.path.join(BASE_DIR, "stock")      # 개별 종목 저장 폴더
COMBINED_DIR = os.path.join(BASE_DIR, "combined") # 전체 통합 파일 저장 폴더

# 폴더 생성
os.makedirs(INDEX_DIR, exist_ok=True)
os.makedirs(STOCK_DIR, exist_ok=True)
os.makedirs(COMBINED_DIR, exist_ok=True)


# ==========================================
# [함수] 개별 종목 데이터 수집 worker
# ==========================================
def fetch_ticker_data(ticker):
    """
    개별 종목의 OHLCV, Fundamental(PBR, BPS), MarketCap을 수집하여 병합 후 저장합니다.
    """
    save_path = os.path.join(STOCK_DIR, f"{ticker}.csv")
    
    # 이미 파일이 있으면 건너뛰기 (이어받기 기능)
    if os.path.exists(save_path):
        return f"{ticker}: Skipped (Already exists)"

    try:
        # 랜덤 딜레이 (IP 차단 방지)
        time.sleep(random.uniform(0.1, 0.5))

        # A. 주가 (OHLCV)
        df_ohlcv = stock.get_market_ohlcv(START_DATE, END_DATE, ticker)
        if df_ohlcv is None or df_ohlcv.empty:
            return f"{ticker}: No OHLCV data"
        
        # 필요한 컬럼만 선택 (종가) - 요청사항: 일별 종가
        df_close = df_ohlcv[['종가']].rename(columns={'종가': 'Close'})

        # B. 펀더멘털 (PBR, BPS) - 요청사항: PBR, Book Value
        df_fund = stock.get_market_fundamental(START_DATE, END_DATE, ticker)
        
        # 펀더멘털 데이터프레임 초기화
        df_fund_subset = pd.DataFrame(index=df_close.index)
        
        if df_fund is not None and not df_fund.empty:
            # PBR
            if 'PBR' in df_fund.columns:
                df_fund_subset['PBR'] = df_fund['PBR']
            # BPS (Book Value Per Share)
            if 'BPS' in df_fund.columns:
                df_fund_subset['BPS'] = df_fund['BPS']
        
        # 데이터가 없는 경우 NaN으로 채워짐

        # C. 시가총액 - 요청사항: 시가총액
        df_cap = stock.get_market_cap(START_DATE, END_DATE, ticker)
        if df_cap is not None and not df_cap.empty:
            df_mcap = df_cap[['시가총액']].rename(columns={'시가총액': 'MarketCap'})
        else:
            df_mcap = pd.DataFrame(index=df_close.index, columns=['MarketCap'])

        # D. 병합
        # Close를 기준으로 Left Join
        df_merged = df_close.join(df_fund_subset, how='left').join(df_mcap, how='left')
        df_merged.index.name = "Date"

        # E. 저장
        df_merged.to_csv(save_path, encoding="utf-8-sig")
        return f"{ticker}: Success"

    except Exception as e:
        return f"{ticker}: Error ({e})"


# ==========================================
# [메인] 실행 로직
# ==========================================
if __name__ == '__main__':
    # 1. 지수(Index) 데이터 수집
    print(f"[{datetime.now()}] 1. 지수 데이터 수집 시작 (KOSPI 1001, KOSPI200 1028)...")
    try:
        # KOSPI
        df_kospi = stock.get_index_ohlcv(START_DATE, END_DATE, "1001")
        df_kospi = df_kospi[['종가']].rename(columns={'종가': 'KOSPI'})
        df_kospi.index.name = 'Date'
        df_kospi.to_csv(os.path.join(INDEX_DIR, "KOSPI.csv"), encoding="utf-8-sig")

        # KOSPI 200
        df_k200 = stock.get_index_ohlcv(START_DATE, END_DATE, "1028")
        df_k200 = df_k200[['종가']].rename(columns={'종가': 'KOSPI200'})
        df_k200.index.name = 'Date'
        df_k200.to_csv(os.path.join(INDEX_DIR, "KOSPI200.csv"), encoding="utf-8-sig")

        # [지수 통합 파일 생성]
        df_index_combined = pd.concat([df_kospi, df_k200], axis=1, join='outer')
        df_index_combined.to_csv(os.path.join(INDEX_DIR, "KOSPI_Combined.csv"), encoding="utf-8-sig")
        
        print("  -> 지수 저장 완료.")
    except Exception as e:
        print(f"  -> 지수 수집 실패: {e}")

    # 2. 과거 종목 리스트 스캔 (생존 편향 제거)
    print(f"\n[{datetime.now()}] 2. 과거 종목 리스트 스캔 (1995~현재)...")
    date_range = pd.date_range(START_DATE, END_DATE, freq='YE') # 매년 말일 기준
    all_tickers = set()

    # Ticker 스캔은 가볍으므로 단일 프로세스로 진행
    for d in tqdm(date_range, desc="Scanning Tickers"):
        target_date = d.strftime("%Y%m%d")
        try:
            ksp = stock.get_market_ticker_list(target_date, market="KOSPI")
            kdq = stock.get_market_ticker_list(target_date, market="KOSDAQ")
            all_tickers.update(ksp)
            all_tickers.update(kdq)
        except:
            continue
    
    # 현재 시점 Ticker 추가
    all_tickers.update(stock.get_market_ticker_list(END_DATE, market="KOSPI"))
    all_tickers.update(stock.get_market_ticker_list(END_DATE, market="KOSDAQ"))
    
    sorted_tickers = sorted(list(all_tickers))
    print(f"[{datetime.now()}] 총 수집 대상 종목 수: {len(sorted_tickers)}개")

    # 3. 병렬 처리로 개별 종목 데이터 수집
    print(f"\n[{datetime.now()}] 3. 멀티프로세싱 데이터 수집 시작 (CPU 활용)...")
    
    # 코어 수 확인 (안전을 위해 절반~전체 사용, 여기선 8개 혹은 CPU count)
    num_processes = min(multiprocessing.cpu_count(), 8)
    print(f"   -> 사용 프로세스 수: {num_processes}")

    with multiprocessing.Pool(processes=num_processes) as pool:
        # imap_unordered로 순서 상관없이 처리하되 진행률 표시
        results = list(tqdm(pool.imap(fetch_ticker_data, sorted_tickers), 
                           total=len(sorted_tickers), 
                           desc="Downloading Stocks"))
    
    # 에러 로그 확인
    errors = [res for res in results if "Error" in res]
    if errors:
        print(f"   -> 에러 발생 {len(errors)}건. error_log.txt 확인 필요.")
        with open(os.path.join(BASE_DIR, "error_log.txt"), "w") as f:
            for err in errors:
                f.write(err + "\n")
    else:
        print("   -> 에러 없이 모든 종목 수집 완료.")

    # 4. 통합 (Merge)
    print(f"\n[{datetime.now()}] 4. 데이터 통합 (All -> Parquet)...")
    all_files = glob.glob(os.path.join(STOCK_DIR, "*.csv"))
    
    if all_files:
        # 통합도 메모리가 많이 필요하므로 주의
        all_data_list = []
        for file in tqdm(all_files, desc="Reading CSVs"):
            try:
                df = pd.read_csv(file)
                df['Code'] = os.path.basename(file).replace(".csv", "") # 종목코드 추가
                all_data_list.append(df)
            except:
                continue
        
        if all_data_list:
            df_final = pd.concat(all_data_list, ignore_index=True)
            
            # Parquet 저장
            try:
                save_path_parquet = os.path.join(COMBINED_DIR, "ALL_STOCKS_HISTORY.parquet")
                df_final.to_parquet(save_path_parquet)
                print(f"  -> 통합 파일 저장 완료: {save_path_parquet}")
            except Exception as e:
                print(f"  -> Parquet 저장 실패 ({e}), CSV로 시도합니다.")
                save_path_csv = os.path.join(COMBINED_DIR, "ALL_STOCKS_HISTORY.csv")
                df_final.to_csv(save_path_csv, index=False, encoding="utf-8-sig")

    print(f"\n[{datetime.now()}] 모든 작업 종료.")