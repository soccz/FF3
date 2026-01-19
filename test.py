"""
Fama-French 3-Factor Model Implementation for Korean Stock Market
완전한 데이터 전처리부터 통계 분석까지 구현
"""

import pandas as pd
import numpy as np
from datetime import datetime
from scipy import stats
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')


class FamaFrench3Factor:
    """Fama-French 3-Factor Model 구현 클래스"""
    
    def __init__(self, 
                 min_price=1000, 
                 bottom_market_cap_percentile=30,
                 formation_month=6):
        """
        Parameters:
        -----------
        min_price : float
            최소 주가 기준 (default: 1000원)
        bottom_market_cap_percentile : float
            제외할 시가총액 하위 백분위 (default: 30%)
        formation_month : int
            포트폴리오 형성 월 (default: 6월)
        """
        self.min_price = min_price
        self.bottom_market_cap_percentile = bottom_market_cap_percentile
        self.formation_month = formation_month
        
        self.price_df = None
        self.financial_df = None
        self.kospi200_df = None
        self.rf_df = None
        
        self.june_data = None
        self.portfolio_returns = None
        self.all_factors = None
        self.factor_stats = None
        self.regression_results = None
    
    def load_data(self, price_path, financial_path, kospi200_path, rf_path):
        """데이터 로드"""
        print("=" * 60)
        print("1. 데이터 로드 중...")
        print("=" * 60)
        
        self.price_df = pd.read_csv(price_path)
        self.financial_df = pd.read_csv(financial_path)
        self.kospi200_df = pd.read_csv(kospi200_path)
        self.rf_df = pd.read_csv(rf_path)
        
        print(f"주가 데이터: {len(self.price_df):,} rows")
        print(f"재무 데이터: {len(self.financial_df):,} rows")
        print(f"KOSPI200 데이터: {len(self.kospi200_df):,} rows")
        print(f"무위험 수익률 데이터: {len(self.rf_df):,} rows")
        print()
        
        return self
    
    def preprocess_dates(self, df, date_column='date'):
        """날짜 형식 통일 및 정렬"""
        df[date_column] = pd.to_datetime(df[date_column])
        
        if 'stock_code' in df.columns:
            df = df.sort_values([date_column, 'stock_code'])
        else:
            df = df.sort_values([date_column])
        
        return df
    
    def clean_price_data(self, df):
        """주가 데이터 정제"""
        initial_rows = len(df)
        
        # 결측치 제거
        df = df.dropna(subset=['close_price'])
        
        # 음수 가격 제거
        df = df[df['close_price'] > 0]
        
        # 최소 가격 필터
        df = df[df['close_price'] >= self.min_price]
        
        # 거래량이 0인 날 제거
        if 'volume' in df.columns:
            df = df[df['volume'] > 0]
        
        removed_rows = initial_rows - len(df)
        print(f"가격 필터링: {removed_rows:,} rows 제거 ({removed_rows/initial_rows*100:.2f}%)")
        
        return df
    
    def calculate_market_cap(self, price_df, financial_df):
        """시가총액 계산"""
        merged = pd.merge(
            price_df,
            financial_df[['date', 'stock_code', 'shares_outstanding']],
            on=['date', 'stock_code'],
            how='left'
        )
        
        merged['market_cap'] = merged['close_price'] * merged['shares_outstanding']
        
        # 시가총액 계산 불가능한 행 제거
        merged = merged.dropna(subset=['market_cap'])
        
        return merged
    
    def calculate_bm_ratio(self, df, financial_df):
        """Book-to-Market Ratio 계산"""
        df = pd.merge(
            df,
            financial_df[['date', 'stock_code', 'book_value']],
            on=['date', 'stock_code'],
            how='left'
        )
        
        df['bm_ratio'] = df['book_value'] / df['market_cap']
        
        # 음수 자본 제거
        initial_rows = len(df)
        df = df[df['book_value'] > 0]
        removed_rows = initial_rows - len(df)
        
        if removed_rows > 0:
            print(f"음수 자본 제거: {removed_rows:,} rows")
        
        return df
    
    def preprocess_data(self):
        """전체 데이터 전처리"""
        print("=" * 60)
        print("2. 데이터 전처리 중...")
        print("=" * 60)
        
        # 날짜 전처리
        self.price_df = self.preprocess_dates(self.price_df)
        self.financial_df = self.preprocess_dates(self.financial_df)
        self.kospi200_df = self.preprocess_dates(self.kospi200_df)
        self.rf_df = self.preprocess_dates(self.rf_df)
        
        # 주가 데이터 정제
        self.price_df = self.clean_price_data(self.price_df)
        
        # 시가총액 계산
        df = self.calculate_market_cap(self.price_df, self.financial_df)
        
        # BM ratio 계산
        df = self.calculate_bm_ratio(df, self.financial_df)
        
        self.processed_df = df
        
        print(f"전처리 완료: {len(df):,} rows")
        print(f"종목 수: {df['stock_code'].nunique():,}")
        print(f"기간: {df['date'].min()} ~ {df['date'].max()}")
        print()
        
        return self
    
    def get_formation_data(self):
        """매년 6월 말 기준 포트폴리오 형성 데이터 추출"""
        df = self.processed_df.copy()
        
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        
        # 형성 월 데이터만 추출
        formation_data = df[df['month'] == self.formation_month].copy()
        
        # 각 연도의 마지막 거래일 선택
        formation_data = formation_data.groupby(['year', 'stock_code']).last().reset_index()
        
        return formation_data
    
    def filter_by_market_cap(self, june_data):
        """시가총액 하위 n% 제거"""
        initial_stocks = len(june_data)
        
        filtered_data = []
        
        for year in june_data['year'].unique():
            year_data = june_data[june_data['year'] == year].copy()
            
            # 하위 n% 기준값 계산
            threshold = year_data['market_cap'].quantile(
                self.bottom_market_cap_percentile / 100
            )
            
            # 필터링
            year_data = year_data[year_data['market_cap'] >= threshold]
            filtered_data.append(year_data)
        
        result = pd.concat(filtered_data, ignore_index=True)
        
        removed_stocks = initial_stocks - len(result)
        print(f"시가총액 하위 {self.bottom_market_cap_percentile}% 제거: "
              f"{removed_stocks:,} stocks ({removed_stocks/initial_stocks*100:.2f}%)")
        
        return result
    
    def classify_portfolios(self, june_data):
        """2x3 포트폴리오 분류"""
        june_data = june_data.copy()
        
        for year in june_data['year'].unique():
            year_mask = june_data['year'] == year
            year_data = june_data[year_mask]
            
            # Size 분류 (중앙값 기준)
            size_median = year_data['market_cap'].median()
            june_data.loc[year_mask, 'size_group'] = np.where(
                year_data['market_cap'] <= size_median, 'Small', 'Big'
            )
            
            # BM 분류 (30%, 70% 기준)
            bm_30 = year_data['bm_ratio'].quantile(0.30)
            bm_70 = year_data['bm_ratio'].quantile(0.70)
            
            conditions = [
                year_data['bm_ratio'] <= bm_30,
                (year_data['bm_ratio'] > bm_30) & (year_data['bm_ratio'] <= bm_70),
                year_data['bm_ratio'] > bm_70
            ]
            choices = ['Growth', 'Neutral', 'Value']
            
            june_data.loc[year_mask, 'bm_group'] = np.select(conditions, choices)
        
        # 포트폴리오 레이블 생성
        june_data['portfolio'] = june_data['size_group'] + '_' + june_data['bm_group']
        
        # 포트폴리오별 종목 수 출력
        print("\n포트폴리오별 평균 종목 수:")
        portfolio_counts = june_data.groupby('portfolio')['stock_code'].count()
        for portfolio, count in portfolio_counts.items():
            avg_count = count / june_data['year'].nunique()
            print(f"  {portfolio}: {avg_count:.1f}")
        
        return june_data
    
    def form_portfolios(self):
        """포트폴리오 형성"""
        print("=" * 60)
        print("3. 포트폴리오 형성 중...")
        print("=" * 60)
        
        # 6월 말 데이터 추출
        june_data = self.get_formation_data()
        print(f"형성 기준일 데이터: {len(june_data):,} stocks")
        
        # 시가총액 필터링
        june_data = self.filter_by_market_cap(june_data)
        
        # 포트폴리오 분류
        june_data = self.classify_portfolios(june_data)
        
        self.june_data = june_data
        
        print(f"\n최종 포트폴리오: {len(june_data):,} stocks")
        print(f"연도 범위: {june_data['year'].min()} ~ {june_data['year'].max()}")
        print()
        
        return self
    
    def calculate_returns(self):
        """일별 수익률 계산"""
        df = self.price_df.copy()
        df = df.sort_values(['stock_code', 'date'])
        
        # 종목별 수익률 계산
        df['return'] = df.groupby('stock_code')['close_price'].pct_change()
        
        # 첫 날 수익률 제거
        df = df.dropna(subset=['return'])
        
        # 이상치 제거 (일간 수익률 ±50% 초과)
        initial_rows = len(df)
        df = df[(df['return'] > -0.5) & (df['return'] < 0.5)]
        removed_rows = initial_rows - len(df)
        
        if removed_rows > 0:
            print(f"수익률 이상치 제거: {removed_rows:,} rows ({removed_rows/initial_rows*100:.2f}%)")
        
        return df
    
    def calculate_portfolio_returns(self, price_df):
        """포트폴리오별 일별 가치가중 수익률 계산"""
        portfolio_returns = []
        
        years = sorted(self.june_data['year'].unique())
        
        for i, year in enumerate(years):
            print(f"  연도 {year} 수익률 계산 중... ({i+1}/{len(years)})")
            
            # 해당 연도 포트폴리오 구성
            year_portfolios = self.june_data[self.june_data['year'] == year]
            
            # 수익률 계산 기간: t년 7월 1일 ~ t+1년 6월 30일
            start_date = pd.Timestamp(f'{year}-07-01')
            end_date = pd.Timestamp(f'{year+1}-06-30')
            
            # 해당 기간 주가 데이터
            period_prices = price_df[
                (price_df['date'] >= start_date) & 
                (price_df['date'] <= end_date)
            ].copy()
            
            # 포트폴리오 정보 병합
            period_prices = pd.merge(
                period_prices,
                year_portfolios[['stock_code', 'portfolio', 'market_cap']],
                on='stock_code',
                how='inner'
            )
            
            # 각 날짜, 각 포트폴리오별 가치가중 수익률 계산
            grouped = period_prices.groupby(['date', 'portfolio'])
            
            for (date, portfolio), group in grouped:
                # 가치가중 수익률
                total_mcap = group['market_cap'].sum()
                
                if total_mcap > 0:
                    group['weight'] = group['market_cap'] / total_mcap
                    vw_return = (group['weight'] * group['return']).sum()
                    
                    portfolio_returns.append({
                        'date': date,
                        'portfolio': portfolio,
                        'return': vw_return,
                        'year_formed': year
                    })
        
        return pd.DataFrame(portfolio_returns)
    
    def calculate_returns_and_portfolios(self):
        """수익률 및 포트폴리오 수익률 계산"""
        print("=" * 60)
        print("4. 수익률 계산 중...")
        print("=" * 60)
        
        # 일별 수익률 계산
        price_with_returns = self.calculate_returns()
        print(f"수익률 데이터: {len(price_with_returns):,} rows")
        
        # 포트폴리오 수익률 계산
        print("\n포트폴리오 수익률 계산:")
        portfolio_returns = self.calculate_portfolio_returns(price_with_returns)
        
        self.portfolio_returns = portfolio_returns
        
        print(f"\n포트폴리오 수익률: {len(portfolio_returns):,} rows")
        print(f"기간: {portfolio_returns['date'].min()} ~ {portfolio_returns['date'].max()}")
        print()
        
        return self
    
    def calculate_smb_hml(self):
        """SMB, HML factor 계산"""
        # pivot: date × portfolio 형태로 변환
        pivot_returns = self.portfolio_returns.pivot_table(
            index='date',
            columns='portfolio',
            values='return'
        )
        
        # SMB 계산
        smb = (
            (pivot_returns['Small_Value'] + 
             pivot_returns['Small_Neutral'] + 
             pivot_returns['Small_Growth']) / 3
            -
            (pivot_returns['Big_Value'] + 
             pivot_returns['Big_Neutral'] + 
             pivot_returns['Big_Growth']) / 3
        )
        
        # HML 계산
        hml = (
            (pivot_returns['Small_Value'] + pivot_returns['Big_Value']) / 2
            -
            (pivot_returns['Small_Growth'] + pivot_returns['Big_Growth']) / 2
        )
        
        factors = pd.DataFrame({
            'date': smb.index,
            'SMB': smb.values,
            'HML': hml.values
        })
        
        return factors
    
    def calculate_market_factor(self):
        """Market factor (Rm - Rf) 계산"""
        # KOSPI200 수익률 계산
        kospi_df = self.kospi200_df.copy()
        kospi_df = kospi_df.sort_values('date')
        kospi_df['market_return'] = kospi_df['kospi200_close'].pct_change()
        
        # 무위험 수익률과 병합
        market_factor = pd.merge(
            kospi_df[['date', 'market_return']],
            self.rf_df[['date', 'risk_free_rate']],
            on='date',
            how='inner'
        )
        
        # 일별 무위험 수익률로 환산 (연율 가정)
        market_factor['rf_daily'] = (1 + market_factor['risk_free_rate']) ** (1/252) - 1
        
        # Market premium 계산
        market_factor['MKT'] = market_factor['market_return'] - market_factor['rf_daily']
        
        return market_factor[['date', 'MKT', 'rf_daily']]
    
    def calculate_factors(self):
        """모든 factor 계산"""
        print("=" * 60)
        print("5. Factor 계산 중...")
        print("=" * 60)
        
        # SMB, HML 계산
        factors = self.calculate_smb_hml()
        print("SMB, HML 계산 완료")
        
        # Market factor 계산
        market_factor = self.calculate_market_factor()
        print("Market factor 계산 완료")
        
        # 모든 factor 병합
        all_factors = pd.merge(
            factors,
            market_factor,
            on='date',
            how='inner'
        )
        
        self.all_factors = all_factors
        
        print(f"\n최종 factor 데이터: {len(all_factors):,} days")
        print(f"기간: {all_factors['date'].min()} ~ {all_factors['date'].max()}")
        print()
        
        return self
    
    def analyze_factors(self):
        """Factor 통계 분석"""
        print("=" * 60)
        print("6. Factor 통계 분석 중...")
        print("=" * 60)
        
        results = {}
        
        for factor in ['MKT', 'SMB', 'HML']:
            data = self.all_factors[factor].dropna()
            
            # 기초 통계량
            mean_daily = data.mean()
            mean_annual = mean_daily * 252
            std_daily = data.std()
            std_annual = std_daily * np.sqrt(252)
            
            # t-test (귀무가설: 평균 = 0)
            t_stat, p_value = stats.ttest_1samp(data, 0)
            
            # Sharpe ratio
            sharpe = mean_annual / std_annual if std_annual != 0 else np.nan
            
            results[factor] = {
                'Mean (Daily)': mean_daily,
                'Mean (Annual)': mean_annual,
                'Std (Daily)': std_daily,
                'Std (Annual)': std_annual,
                'Sharpe Ratio': sharpe,
                't-statistic': t_stat,
                'p-value': p_value,
                'N': len(data)
            }
        
        self.factor_stats = pd.DataFrame(results).T
        
        print("\nFactor 기초 통계량:")
        print(self.factor_stats.to_string())
        print()
        
        # 상관계수 행렬
        corr_matrix = self.all_factors[['MKT', 'SMB', 'HML']].corr()
        print("\nFactor 상관계수 행렬:")
        print(corr_matrix.to_string())
        print()
        
        return self
    
    def run_regression(self):
        """Fama-French 3-Factor 회귀분석"""
        print("=" * 60)
        print("7. 회귀분석 실행 중...")
        print("=" * 60)
        
        regression_results = []
        
        portfolios = self.portfolio_returns['portfolio'].unique()
        
        for i, portfolio in enumerate(portfolios):
            print(f"  {portfolio} 회귀분석 중... ({i+1}/{len(portfolios)})")
            
            # 포트폴리오 수익률 추출
            port_data = self.portfolio_returns[
                self.portfolio_returns['portfolio'] == portfolio
            ][['date', 'return']].copy()
            
            # Factor 데이터와 병합
            regression_data = pd.merge(
                port_data,
                self.all_factors,
                on='date',
                how='inner'
            )
            
            # 초과수익률 계산
            regression_data['excess_return'] = (
                regression_data['return'] - regression_data['rf_daily']
            )
            
            # 회귀분석
            y = regression_data['excess_return']
            X = regression_data[['MKT', 'SMB', 'HML']]
            X = sm.add_constant(X)
            
            model = sm.OLS(y, X).fit()
            
            # 결과 저장
            regression_results.append({
                'Portfolio': portfolio,
                'Alpha': model.params['const'],
                'Alpha_t': model.tvalues['const'],
                'Alpha_p': model.pvalues['const'],
                'Beta_MKT': model.params['MKT'],
                'Beta_MKT_t': model.tvalues['MKT'],
                'Beta_MKT_p': model.pvalues['MKT'],
                'Beta_SMB': model.params['SMB'],
                'Beta_SMB_t': model.tvalues['SMB'],
                'Beta_SMB_p': model.pvalues['SMB'],
                'Beta_HML': model.params['HML'],
                'Beta_HML_t': model.tvalues['HML'],
                'Beta_HML_p': model.pvalues['HML'],
                'R²': model.rsquared,
                'Adj_R²': model.rsquared_adj,
                'F-stat': model.fvalue,
                'F_p': model.f_pvalue,
                'N': len(y)
            })
        
        self.regression_results = pd.DataFrame(regression_results)
        
        print("\n회귀분석 결과:")
        print(self.regression_results.to_string())
        print()
        
        return self
    
    def save_results(self, output_dir='results'):
        """결과 저장"""
        print("=" * 60)
        print("8. 결과 저장 중...")
        print("=" * 60)
        
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Factor 데이터 저장
        self.all_factors.to_csv(f'{output_dir}/ff3_factors.csv', index=False)
        print(f"Factor 데이터 저장: {output_dir}/ff3_factors.csv")
        
        # Factor 통계량 저장
        self.factor_stats.to_csv(f'{output_dir}/factor_statistics.csv')
        print(f"Factor 통계량 저장: {output_dir}/factor_statistics.csv")
        
        # 회귀분석 결과 저장
        self.regression_results.to_csv(f'{output_dir}/regression_results.csv', index=False)
        print(f"회귀분석 결과 저장: {output_dir}/regression_results.csv")
        
        # 포트폴리오 수익률 저장
        self.portfolio_returns.to_csv(f'{output_dir}/portfolio_returns.csv', index=False)
        print(f"포트폴리오 수익률 저장: {output_dir}/portfolio_returns.csv")
        
        # 포트폴리오 구성 저장
        self.june_data.to_csv(f'{output_dir}/portfolio_composition.csv', index=False)
        print(f"포트폴리오 구성 저장: {output_dir}/portfolio_composition.csv")
        
        print("\n모든 결과 저장 완료!")
        print()
        
        return self
    
    def run(self, price_path, financial_path, kospi200_path, rf_path, 
            output_dir='results'):
        """전체 파이프라인 실행"""
        print("\n" + "=" * 60)
        print("Fama-French 3-Factor Model 분석 시작")
        print("=" * 60 + "\n")
        
        (self
         .load_data(price_path, financial_path, kospi200_path, rf_path)
         .preprocess_data()
         .form_portfolios()
         .calculate_returns_and_portfolios()
         .calculate_factors()
         .analyze_factors()
         .run_regression()
         .save_results(output_dir))
        
        print("=" * 60)
        print("분석 완료!")
        print("=" * 60)
        
        return self


def main():
    """메인 실행 함수"""
    
    # Fama-French 모델 초기화
    ff3 = FamaFrench3Factor(
        min_price=1000,                    # 최소 주가 1000원
        bottom_market_cap_percentile=30,   # 하위 30% 시가총액 제외
        formation_month=6                  # 6월 포트폴리오 형성
    )
    
    # 전체 파이프라인 실행
    ff3.run(
        price_path='daily_stock_prices.csv',
        financial_path='financial_data.csv',
        kospi200_path='kospi200.csv',
        rf_path='risk_free_rate.csv',
        output_dir='results'
    )
    
    # 결과 접근 예시
    print("\n=== 분석 결과 요약 ===")
    print("\n1. Factor 평균 수익률 (연율화):")
    print(ff3.factor_stats[['Mean (Annual)', 't-statistic', 'p-value']])
    
    print("\n2. 대표 포트폴리오 회귀분석 결과:")
    print(ff3.regression_results[
        ['Portfolio', 'Alpha', 'Alpha_t', 'Beta_MKT', 'Beta_SMB', 'Beta_HML', 'R²']
    ].head())
    
    return ff3


if __name__ == "__main__":
    # 실행
    ff3_model = main()
    
    """
    필요한 데이터 파일 형식:
    
    1. daily_stock_prices.csv
       - date, stock_code, close_price, volume
    
    2. financial_data.csv
       - date, stock_code, book_value, shares_outstanding
    
    3. kospi200.csv
       - date, kospi200_close
    
    4. risk_free_rate.csv
       - date, risk_free_rate (연율, 예: 0.03 = 3%)
    """