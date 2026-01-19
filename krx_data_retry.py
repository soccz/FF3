# -*- coding: utf-8 -*-
"""
실패한 종목만 재수집하는 스크립트
중복 인덱스 문제를 해결하여 다시 수집합니다.
"""
import os
import time
import pandas as pd
from datetime import datetime
from pykrx import stock
import random

# ==========================================
# [설정]
# ==========================================
START_DATE = "19950502"
END_DATE = datetime.today().strftime("%Y%m%d")
BASE_DIR = "./krx_data_final"
STOCK_DIR = os.path.join(BASE_DIR, "stock")

# 실패한 종목 리스트 (error_log.txt에서 추출)
FAILED_TICKERS = [
    "006890", "007660", "010040", "010960", "014590",
    "016450", "017370", "020560", "021240", "023810",
    "024110", "024720", "027740", "030610", "032390",
    "032640", "033180", "033270", "033530", "034120",
    "034300", "035250", "035510", "036530", "036570"
]

def fetch_ticker_data_fixed(ticker):
    """
    중복 인덱스를 제거한 버전의 데이터 수집 함수
    """
    save_path = os.path.join(STOCK_DIR, ticker + ".csv")
    
    try:
        # 랜덤 딜레이
        time.sleep(random.uniform(0.3, 0.8))

        # A. 주가 (OHLCV)
        df_ohlcv = stock.get_market_ohlcv(START_DATE, END_DATE, ticker)
        if df_ohlcv is None or df_ohlcv.empty:
            return ticker + ": No OHLCV data"
        
        df_close = df_ohlcv[['종가']].rename(columns={'종가': 'Close'})
        # 중복 인덱스 제거 (마지막 값 유지)
        df_close = df_close[~df_close.index.duplicated(keep='last')]

        # B. 펀더멘털 (PBR, BPS)
        df_fund = stock.get_market_fundamental(START_DATE, END_DATE, ticker)
        df_fund_subset = pd.DataFrame(index=df_close.index)
        
        if df_fund is not None and not df_fund.empty:
            # 중복 인덱스 제거
            df_fund = df_fund[~df_fund.index.duplicated(keep='last')]
            if 'PBR' in df_fund.columns:
                df_fund_subset['PBR'] = df_fund['PBR']
            if 'BPS' in df_fund.columns:
                df_fund_subset['BPS'] = df_fund['BPS']

        # C. 시가총액
        df_cap = stock.get_market_cap(START_DATE, END_DATE, ticker)
        if df_cap is not None and not df_cap.empty:
            # 중복 인덱스 제거
            df_cap = df_cap[~df_cap.index.duplicated(keep='last')]
            df_mcap = df_cap[['시가총액']].rename(columns={'시가총액': 'MarketCap'})
        else:
            df_mcap = pd.DataFrame(index=df_close.index, columns=['MarketCap'])

        # D. 병합
        df_merged = df_close.join(df_fund_subset, how='left').join(df_mcap, how='left')
        df_merged.index.name = "Date"

        # E. 저장
        df_merged.to_csv(save_path, encoding="utf-8-sig")
        return ticker + ": Success (" + str(len(df_merged)) + " rows)"

    except Exception as e:
        return ticker + ": Error (" + str(e) + ")"


if __name__ == '__main__':
    print("[" + str(datetime.now()) + "] 실패한 " + str(len(FAILED_TICKERS)) + "개 종목 재수집 시작...")
    print("=" * 50)
    
    results = []
    for i, ticker in enumerate(FAILED_TICKERS, 1):
        print("[" + str(i) + "/" + str(len(FAILED_TICKERS)) + "] " + ticker + " 수집 중...", end=" ")
        result = fetch_ticker_data_fixed(ticker)
        print(result.split(": ", 1)[1])
        results.append(result)
    
    print("=" * 50)
    
    # 결과 요약
    success = sum(1 for r in results if "Success" in r)
    errors = [r for r in results if "Error" in r]
    
    print("\nSuccess: " + str(success) + "개")
    print("Failed: " + str(len(errors)) + "개")
    
    if errors:
        print("\n실패 목록:")
        for err in errors:
            print("  - " + err)
    
    print("\n[" + str(datetime.now()) + "] 완료!")
