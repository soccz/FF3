# -*- coding: utf-8 -*-
"""
================================================================================
Fama-French 3-Factor Model - 시각화 (Visualization)
================================================================================

📚 시각화의 목적
================================================================================

1. 팩터 수익률 시계열
   - 시간에 따른 팩터 프리미엄 변화 관찰
   - 경기 사이클과 팩터 성과의 관계 파악
   - 예: 2008년 금융위기 시 SMB/HML 어떻게 변했는가?

2. 누적 수익률 차트
   - 장기 투자 관점에서 각 팩터의 성과
   - "$1 투자 시 얼마가 되었나?" 시뮬레이션

3. 팩터 상관관계
   - 팩터 간 독립성 확인
   - 다중공선성 문제 파악
   - 분산투자 효과 분석

4. 회귀분석 결과 시각화
   - 종목별 팩터 노출도 분포
   - Alpha 분포 및 유의성
   - Size-Value 스타일 맵

================================================================================
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager
import seaborn as sns
from glob import glob
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# [설정] 그래프 스타일
# ==========================================

# 한글 폰트 설정 (Ubuntu/Linux)
# 시스템에 설치된 한글 폰트 찾기
font_paths = [
    '/usr/share/fonts/truetype/nanum/NanumGothic.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
]
for font_path in font_paths:
    if os.path.exists(font_path):
        font_manager.fontManager.addfont(font_path)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=font_path).get_name()
        break

# 마이너스 기호 깨짐 방지
plt.rcParams['axes.unicode_minus'] = False

# 기본 스타일 설정
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12

# 경로 설정
FACTOR_DIR = "./ff3_factors"
RESULTS_DIR = "./ff3_results"
OUTPUT_DIR = "./ff3_charts"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# [함수] 팩터 데이터 로딩
# ==========================================

def load_factors():
    """FF3 팩터 데이터 로딩"""
    factor_path = os.path.join(FACTOR_DIR, "ff3_factors_korea.csv")
    if not os.path.exists(factor_path):
        raise FileNotFoundError(f"팩터 파일 없음: {factor_path}")
    
    df = pd.read_csv(factor_path, parse_dates=['Date'], index_col='Date')
    return df.sort_index()


def load_regression_results():
    """회귀분석 결과 로딩"""
    results_path = os.path.join(RESULTS_DIR, "ff3_regression_results.csv")
    if os.path.exists(results_path):
        return pd.read_csv(results_path)
    return None


# ==========================================
# [시각화 1] 팩터 수익률 시계열
# ==========================================

def plot_factor_timeseries(factors, save=True):
    """
    📈 팩터 수익률 시계열 차트
    
    이 차트가 보여주는 것:
    ─────────────────────────────────────────────────────
    - 각 팩터의 일별 수익률 변동
    - 시장 상황에 따른 팩터 성과 변화
    - 팩터 간 동조화/역행 패턴
    
    해석 포인트:
    ─────────────────────────────────────────────────────
    - 특정 시기에 특정 팩터가 크게 움직였다면?
      -> 그 시기의 시장 상황과 연결하여 해석
    - 예: 2020년 코로나 -> 성장주(HML<0) 강세, SMB 변동^
    """
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    
    # ────────────────────────────────────────────────────────────────
    # 1. MKT-RF (시장 초과수익률)
    # ────────────────────────────────────────────────────────────────
    ax1 = axes[0]
    ax1.fill_between(factors.index, factors['MKT_RF']*100, 0, 
                     where=factors['MKT_RF']>=0, color='#2ecc71', alpha=0.5, label='Positive')
    ax1.fill_between(factors.index, factors['MKT_RF']*100, 0, 
                     where=factors['MKT_RF']<0, color='#e74c3c', alpha=0.5, label='Negative')
    ax1.axhline(y=0, color='black', linewidth=0.5)
    ax1.set_ylabel('MKT-RF (%)')
    ax1.set_title('Market Risk Premium (MKT-RF): 시장 초과수익률')
    ax1.legend(loc='upper right')
    
    # ────────────────────────────────────────────────────────────────
    # 2. SMB (소형주 프리미엄)
    # ────────────────────────────────────────────────────────────────
    ax2 = axes[1]
    ax2.fill_between(factors.index, factors['SMB']*100, 0, 
                     where=factors['SMB']>=0, color='#3498db', alpha=0.5, label='Small > Big')
    ax2.fill_between(factors.index, factors['SMB']*100, 0, 
                     where=factors['SMB']<0, color='#9b59b6', alpha=0.5, label='Big > Small')
    ax2.axhline(y=0, color='black', linewidth=0.5)
    ax2.set_ylabel('SMB (%)')
    ax2.set_title('Small Minus Big (SMB): 소형주 vs 대형주')
    ax2.legend(loc='upper right')
    
    # ────────────────────────────────────────────────────────────────
    # 3. HML (가치 프리미엄)
    # ────────────────────────────────────────────────────────────────
    ax3 = axes[2]
    ax3.fill_between(factors.index, factors['HML']*100, 0, 
                     where=factors['HML']>=0, color='#e67e22', alpha=0.5, label='Value > Growth')
    ax3.fill_between(factors.index, factors['HML']*100, 0, 
                     where=factors['HML']<0, color='#1abc9c', alpha=0.5, label='Growth > Value')
    ax3.axhline(y=0, color='black', linewidth=0.5)
    ax3.set_ylabel('HML (%)')
    ax3.set_title('High Minus Low (HML): 가치주 vs 성장주')
    ax3.legend(loc='upper right')
    ax3.set_xlabel('Date')
    
    # X축 날짜 포맷
    ax3.xaxis.set_major_locator(mdates.YearLocator(2))
    ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    
    plt.tight_layout()
    
    if save:
        save_path = os.path.join(OUTPUT_DIR, "01_factor_timeseries.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ 저장: {save_path}")
    
    plt.show()
    return fig


# ==========================================
# [시각화 2] 누적 수익률 차트
# ==========================================

def plot_cumulative_returns(factors, save=True):
    """
    📈 누적 수익률 차트 ($1 투자 시뮬레이션)
    
    이 차트가 보여주는 것:
    ─────────────────────────────────────────────────────
    - 팩터 포트폴리오에 $1 투자 시 성장 곡선
    - 장기 팩터 프리미엄의 존재 여부
    - 팩터별 리스크-리턴 특성
    
    계산 방법:
    ─────────────────────────────────────────────────────
    누적수익률 = ∏(1 + r_t) - 1
    또는 $1 투자 가치 = ∏(1 + r_t)
    
    cumprod() 함수: 누적 곱셈
    """
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # ────────────────────────────────────────────────────────────────
    # 누적 수익률 계산
    # 
    # (1 + r).cumprod() = 복리 성장
    # 예: [1.01, 1.02, 0.99] -> [1.01, 1.0302, 1.0199]
    # ────────────────────────────────────────────────────────────────
    cum_mkt = (1 + factors['MKT_RF']).cumprod()
    cum_smb = (1 + factors['SMB']).cumprod()
    cum_hml = (1 + factors['HML']).cumprod()
    
    # ────────────────────────────────────────────────────────────────
    # 그래프 그리기
    # ────────────────────────────────────────────────────────────────
    ax.plot(cum_mkt.index, cum_mkt, label='MKT-RF (시장)', color='#2ecc71', linewidth=2)
    ax.plot(cum_smb.index, cum_smb, label='SMB (소형주)', color='#3498db', linewidth=2)
    ax.plot(cum_hml.index, cum_hml, label='HML (가치주)', color='#e67e22', linewidth=2)
    
    # 기준선 ($1)
    ax.axhline(y=1, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    
    ax.set_xlabel('Date')
    ax.set_ylabel('Cumulative Return ($1 invested)')
    ax.set_title('FF3 Factor Cumulative Returns: $1 투자 시 성장')
    ax.legend(loc='upper left', fontsize=11)
    
    # ────────────────────────────────────────────────────────────────
    # 최종 값 표시
    # ────────────────────────────────────────────────────────────────
    final_date = factors.index[-1]
    ax.annotate(f'MKT: ${cum_mkt.iloc[-1]:.2f}', 
                xy=(final_date, cum_mkt.iloc[-1]), fontsize=10, color='#2ecc71')
    ax.annotate(f'SMB: ${cum_smb.iloc[-1]:.2f}', 
                xy=(final_date, cum_smb.iloc[-1]), fontsize=10, color='#3498db')
    ax.annotate(f'HML: ${cum_hml.iloc[-1]:.2f}', 
                xy=(final_date, cum_hml.iloc[-1]), fontsize=10, color='#e67e22')
    
    # 로그 스케일 옵션 (장기 데이터에서 유용)
    # ax.set_yscale('log')
    
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    
    plt.tight_layout()
    
    if save:
        save_path = os.path.join(OUTPUT_DIR, "02_cumulative_returns.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ 저장: {save_path}")
    
    plt.show()
    return fig


# ==========================================
# [시각화 3] 팩터 상관관계 히트맵
# ==========================================

def plot_factor_correlation(factors, save=True):
    """
    📊 팩터 상관관계 히트맵
    
    이 차트가 보여주는 것:
    ─────────────────────────────────────────────────────
    - 팩터 간 상관관계 (-1 ~ +1)
    - 낮은 상관관계 = 팩터가 독립적인 정보 제공
    - 높은 상관관계 = 다중공선성 주의
    
    이상적인 결과:
    ─────────────────────────────────────────────────────
    - MKT와 SMB: 약한 양의 상관 (소형주가 시장과 함께 움직임)
    - MKT와 HML: 약한 상관 또는 0
    - SMB와 HML: 약한 상관 또는 음의 상관
    
    실무적 의미:
    ─────────────────────────────────────────────────────
    - 상관관계가 낮을수록 팩터 조합의 분산투자 효과^
    - 회귀분석에서 다중공선성 문제 완화
    """
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 상관관계 계산
    corr_cols = ['MKT_RF', 'SMB', 'HML']
    corr_matrix = factors[corr_cols].corr()
    
    # 히트맵
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)  # 상삼각 마스크
    
    sns.heatmap(
        corr_matrix, 
        annot=True, 
        fmt='.3f',
        cmap='RdBu_r',  # 빨강(음수) - 파랑(양수)
        center=0,
        vmin=-1, vmax=1,
        square=True,
        linewidths=2,
        cbar_kws={'label': 'Correlation'},
        annot_kws={'size': 14, 'weight': 'bold'},
        ax=ax
    )
    
    ax.set_title('FF3 Factor Correlation Matrix\n팩터 간 상관관계', fontsize=14)
    
    plt.tight_layout()
    
    if save:
        save_path = os.path.join(OUTPUT_DIR, "03_factor_correlation.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ 저장: {save_path}")
    
    plt.show()
    return fig


# ==========================================
# [시각화 4] 팩터 수익률 분포 (히스토그램)
# ==========================================

def plot_factor_distribution(factors, save=True):
    """
    📊 팩터 수익률 분포 (히스토그램)
    
    이 차트가 보여주는 것:
    ─────────────────────────────────────────────────────
    - 각 팩터 수익률의 분포 형태
    - 정규분포와의 비교
    - 꼬리 위험(tail risk) 존재 여부
    
    해석 포인트:
    ─────────────────────────────────────────────────────
    - 평균이 0보다 크면: 장기적으로 양의 프리미엄
    - 분포가 두꺼운 꼬리(fat tail)를 가지면: 극단적 사건 주의
    - 왜도(skewness): 비대칭성
    """
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    factors_to_plot = {
        'MKT_RF': ('Market Risk Premium', '#2ecc71'),
        'SMB': ('Small Minus Big', '#3498db'),
        'HML': ('High Minus Low', '#e67e22')
    }
    
    for ax, (col, (title, color)) in zip(axes, factors_to_plot.items()):
        data = factors[col].dropna() * 100  # %로 변환
        
        # 히스토그램 + KDE
        ax.hist(data, bins=50, density=True, alpha=0.7, color=color, edgecolor='white')
        data.plot(kind='kde', ax=ax, color='black', linewidth=2)
        
        # 평균선
        mean_val = data.mean()
        ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.3f}%')
        ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
        
        # 통계량 표시
        stats_text = (f'Mean: {mean_val:.3f}%\n'
                      f'Std: {data.std():.3f}%\n'
                      f'Skew: {data.skew():.2f}\n'
                      f'Kurt: {data.kurtosis():.2f}')
        ax.text(0.95, 0.95, stats_text, transform=ax.transAxes, 
                verticalalignment='top', horizontalalignment='right',
                fontsize=10, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        ax.set_xlabel('Daily Return (%)')
        ax.set_ylabel('Density')
        ax.set_title(f'{title} Distribution')
        ax.legend(loc='upper left')
    
    plt.tight_layout()
    
    if save:
        save_path = os.path.join(OUTPUT_DIR, "04_factor_distribution.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ 저장: {save_path}")
    
    plt.show()
    return fig


# ==========================================
# [시각화 5] 롤링 팩터 프리미엄 (12개월)
# ==========================================

def plot_rolling_premium(factors, window=252, save=True):
    """
    📈 롤링 팩터 프리미엄 (이동평균)
    
    이 차트가 보여주는 것:
    ─────────────────────────────────────────────────────
    - 시간에 따른 팩터 프리미엄의 변화
    - 팩터 프리미엄의 "지속성" 또는 "반전"
    - 팩터 타이밍의 어려움
    
    왜 롤링 윈도우를 사용하나?
    ─────────────────────────────────────────────────────
    - 일별 수익률은 노이즈가 많음
    - 1년(252일) 이동평균 -> 추세 파악
    - 투자 의사결정에 더 유용한 시그널
    
    해석:
    ─────────────────────────────────────────────────────
    - 0선 위: 해당 기간 팩터 프리미엄 존재
    - 0선 아래: 해당 기간 팩터 역효과
    - 변동성: 팩터 프리미엄의 안정성
    """
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # ────────────────────────────────────────────────────────────────
    # 롤링 평균 계산 (연환산)
    # 
    # 일별 수익률 -> 연환산: r_daily × 252
    # 롤링 윈도우: 과거 252일(1년)의 평균
    # ────────────────────────────────────────────────────────────────
    roll_mkt = factors['MKT_RF'].rolling(window=window).mean() * 252 * 100
    roll_smb = factors['SMB'].rolling(window=window).mean() * 252 * 100
    roll_hml = factors['HML'].rolling(window=window).mean() * 252 * 100
    
    ax.plot(roll_mkt.index, roll_mkt, label='MKT-RF', color='#2ecc71', linewidth=2)
    ax.plot(roll_smb.index, roll_smb, label='SMB', color='#3498db', linewidth=2)
    ax.plot(roll_hml.index, roll_hml, label='HML', color='#e67e22', linewidth=2)
    
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1)
    
    # 음영 영역 (팩터 프리미엄 양수/음수)
    ax.fill_between(roll_smb.index, roll_smb, 0, 
                    where=roll_smb>=0, alpha=0.1, color='#3498db')
    ax.fill_between(roll_hml.index, roll_hml, 0, 
                    where=roll_hml>=0, alpha=0.1, color='#e67e22')
    
    ax.set_xlabel('Date')
    ax.set_ylabel('Rolling 1Y Annualized Return (%)')
    ax.set_title(f'Rolling {window}-Day Factor Premium (Annualized)\n연환산 {window}일 롤링 팩터 프리미엄')
    ax.legend(loc='upper right', fontsize=11)
    
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    
    plt.tight_layout()
    
    if save:
        save_path = os.path.join(OUTPUT_DIR, "05_rolling_premium.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ 저장: {save_path}")
    
    plt.show()
    return fig


# ==========================================
# [시각화 6] 연도별 팩터 수익률 (Bar Chart)
# ==========================================

def plot_annual_returns(factors, save=True):
    """
    📊 연도별 팩터 수익률 Bar Chart
    
    이 차트가 보여주는 것:
    ─────────────────────────────────────────────────────
    - 각 연도별 팩터 성과
    - 팩터 프리미엄의 시간적 변동
    - 특정 연도에 어떤 팩터가 좋았는가?
    
    실무적 의미:
    ─────────────────────────────────────────────────────
    - 팩터 투자의 "인내심" 필요성 확인
    - 팩터가 항상 작동하지 않음 -> 장기 관점 필요
    - 역대 최악/최선의 해 파악
    """
    
    # 연도별 수익률 계산
    factors_annual = factors[['MKT_RF', 'SMB', 'HML']].resample('Y').apply(
        lambda x: (1 + x).prod() - 1
    ) * 100
    factors_annual.index = factors_annual.index.year
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Bar 위치 설정
    x = np.arange(len(factors_annual))
    width = 0.25
    
    bars1 = ax.bar(x - width, factors_annual['MKT_RF'], width, 
                   label='MKT-RF', color='#2ecc71', edgecolor='white')
    bars2 = ax.bar(x, factors_annual['SMB'], width, 
                   label='SMB', color='#3498db', edgecolor='white')
    bars3 = ax.bar(x + width, factors_annual['HML'], width, 
                   label='HML', color='#e67e22', edgecolor='white')
    
    ax.axhline(y=0, color='black', linewidth=0.8)
    
    ax.set_xlabel('Year')
    ax.set_ylabel('Annual Return (%)')
    ax.set_title('FF3 Factor Annual Returns\n연도별 팩터 수익률')
    ax.set_xticks(x)
    ax.set_xticklabels(factors_annual.index, rotation=45)
    ax.legend(loc='upper right')
    
    # 값 라벨 (선택적)
    def add_labels(bars):
        for bar in bars:
            height = bar.get_height()
            if abs(height) > 5:  # 큰 값만 표시
                ax.annotate(f'{height:.0f}',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3 if height > 0 else -10),
                            textcoords="offset points",
                            ha='center', va='bottom' if height > 0 else 'top',
                            fontsize=8)
    
    add_labels(bars1)
    add_labels(bars2)
    add_labels(bars3)
    
    plt.tight_layout()
    
    if save:
        save_path = os.path.join(OUTPUT_DIR, "06_annual_returns.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ 저장: {save_path}")
    
    plt.show()
    return fig


# ==========================================
# [시각화 7] 회귀분석 결과 - Beta 분포
# ==========================================

def plot_beta_distribution(results_df, save=True):
    """
    📊 종목별 베타 분포
    
    이 차트가 보여주는 것:
    ─────────────────────────────────────────────────────
    - 전체 종목의 팩터 노출도 분포
    - 평균적인 종목 특성
    - 극단적인 종목 존재 여부
    """
    
    if results_df is None or results_df.empty:
        print("⚠ 회귀분석 결과가 없습니다.")
        return None
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    betas = {
        'beta_mkt': ('Market Beta (β_MKT)', '#2ecc71'),
        'beta_smb': ('Size Beta (β_SMB)', '#3498db'),
        'beta_hml': ('Value Beta (β_HML)', '#e67e22')
    }
    
    for ax, (col, (title, color)) in zip(axes, betas.items()):
        data = results_df[col].dropna()
        
        ax.hist(data, bins=50, density=True, alpha=0.7, color=color, edgecolor='white')
        
        # 평균/중간값 표시
        mean_val = data.mean()
        median_val = data.median()
        ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.2f}')
        ax.axvline(median_val, color='blue', linestyle=':', linewidth=2, label=f'Median: {median_val:.2f}')
        
        if col == 'beta_mkt':
            ax.axvline(1, color='black', linestyle='-', linewidth=1, alpha=0.5, label='β=1')
        else:
            ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5, label='β=0')
        
        ax.set_xlabel('Beta Value')
        ax.set_ylabel('Density')
        ax.set_title(title)
        ax.legend(loc='upper right', fontsize=9)
    
    plt.tight_layout()
    
    if save:
        save_path = os.path.join(OUTPUT_DIR, "07_beta_distribution.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ 저장: {save_path}")
    
    plt.show()
    return fig


# ==========================================
# [시각화 8] Style Map (SMB vs HML)
# ==========================================

def plot_style_map(results_df, save=True):
    """
    📊 스타일 맵 (Size vs Value)
    
    이 차트가 보여주는 것:
    ─────────────────────────────────────────────────────
    - 각 종목의 투자 스타일 위치
    - X축: β_SMB (Size 노출) -> 왼쪽=대형, 오른쪽=소형
    - Y축: β_HML (Value 노출) -> 위=가치, 아래=성장
    
    4분면 해석:
    ─────────────────────────────────────────────────────
    - 1사분면 (오른쪽 위): Small Value (소형 가치주)
    - 2사분면 (왼쪽 위): Large Value (대형 가치주)
    - 3사분면 (왼쪽 아래): Large Growth (대형 성장주)
    - 4사분면 (오른쪽 아래): Small Growth (소형 성장주)
    """
    
    if results_df is None or results_df.empty:
        print("⚠ 회귀분석 결과가 없습니다.")
        return None
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # 유의한 결과만 (R² > 0.3)
    df = results_df[results_df['r_squared'] > 0.3].copy()
    
    scatter = ax.scatter(
        df['beta_smb'], 
        df['beta_hml'],
        c=df['r_squared'],
        cmap='viridis',
        alpha=0.6,
        s=30
    )
    
    # 축선
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1)
    ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
    
    # 4분면 라벨
    ax.text(1.5, 1.5, 'Small\nValue', fontsize=12, ha='center', color='#e74c3c', fontweight='bold')
    ax.text(-1.5, 1.5, 'Large\nValue', fontsize=12, ha='center', color='#2ecc71', fontweight='bold')
    ax.text(-1.5, -1.5, 'Large\nGrowth', fontsize=12, ha='center', color='#3498db', fontweight='bold')
    ax.text(1.5, -1.5, 'Small\nGrowth', fontsize=12, ha='center', color='#9b59b6', fontweight='bold')
    
    ax.set_xlabel('β_SMB (Size Beta)\n<- Large Cap    Small Cap ->')
    ax.set_ylabel('β_HML (Value Beta)\n<- Growth    Value ->')
    ax.set_title('Stock Style Map: Size vs Value Exposure\n종목별 스타일 맵')
    
    # 컬러바
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('R² (Model Fit)', rotation=270, labelpad=15)
    
    plt.tight_layout()
    
    if save:
        save_path = os.path.join(OUTPUT_DIR, "08_style_map.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ 저장: {save_path}")
    
    plt.show()
    return fig


# ==========================================
# [시각화 9] Alpha 분포 및 유의성
# ==========================================

def plot_alpha_analysis(results_df, save=True):
    """
    📊 Alpha 분석
    
    이 차트가 보여주는 것:
    ─────────────────────────────────────────────────────
    - 전체 종목의 Alpha 분포
    - 유의한 양의 Alpha를 가진 종목 비율
    - "이기는" 주식이 얼마나 있는가?
    
    CAPM/FF3 이론에 따르면:
    ─────────────────────────────────────────────────────
    - 효율적 시장에서 Alpha 평균 ≈ 0
    - 유의한 양의 Alpha = Skill or Anomaly
    """
    
    if results_df is None or results_df.empty:
        print("⚠ 회귀분석 결과가 없습니다.")
        return None
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # ────────────────────────────────────────────────────────────────
    # 1. Alpha 분포 (연환산)
    # ────────────────────────────────────────────────────────────────
    ax1 = axes[0]
    alpha_annual = results_df['alpha'] * 252 * 100  # 연환산 %
    
    ax1.hist(alpha_annual, bins=50, density=True, alpha=0.7, 
             color='#3498db', edgecolor='white')
    
    ax1.axvline(0, color='black', linestyle='-', linewidth=1)
    ax1.axvline(alpha_annual.mean(), color='red', linestyle='--', linewidth=2, 
                label=f'Mean: {alpha_annual.mean():.1f}%')
    ax1.axvline(alpha_annual.median(), color='green', linestyle=':', linewidth=2,
                label=f'Median: {alpha_annual.median():.1f}%')
    
    ax1.set_xlabel('Alpha (Annualized %)')
    ax1.set_ylabel('Density')
    ax1.set_title('Alpha Distribution (Annualized)')
    ax1.legend(loc='upper right')
    
    # ────────────────────────────────────────────────────────────────
    # 2. Alpha 유의성 파이 차트
    # ────────────────────────────────────────────────────────────────
    ax2 = axes[1]
    
    sig_positive = len(results_df[(results_df['alpha_pvalue'] < 0.05) & (results_df['alpha'] > 0)])
    sig_negative = len(results_df[(results_df['alpha_pvalue'] < 0.05) & (results_df['alpha'] < 0)])
    not_sig = len(results_df) - sig_positive - sig_negative
    
    sizes = [sig_positive, sig_negative, not_sig]
    labels = [f'Sig. Positive\n({sig_positive})',
              f'Sig. Negative\n({sig_negative})',
              f'Not Significant\n({not_sig})']
    colors = ['#2ecc71', '#e74c3c', '#95a5a6']
    explode = (0.05, 0.05, 0)
    
    ax2.pie(sizes, explode=explode, labels=labels, colors=colors,
            autopct='%1.1f%%', shadow=False, startangle=90)
    ax2.set_title('Alpha Significance at 5% Level\n(α의 통계적 유의성)')
    
    plt.tight_layout()
    
    if save:
        save_path = os.path.join(OUTPUT_DIR, "09_alpha_analysis.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ 저장: {save_path}")
    
    plt.show()
    return fig


# ==========================================
# [메인] 전체 시각화 실행
# ==========================================

def run_all_visualizations():
    """모든 시각화 실행"""
    
    print("="*70)
    print("   FF3 Factor Visualization")
    print("="*70)
    
    # ────────────────────────────────────────────────────────────────
    # 1. 데이터 로딩
    # ────────────────────────────────────────────────────────────────
    print("\n[1] 데이터 로딩...")
    try:
        factors = load_factors()
        print(f"  -> 팩터 데이터: {len(factors):,}일")
    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("먼저 ff3_factor_builder.py를 실행하세요.")
        return
    
    results_df = load_regression_results()
    if results_df is not None:
        print(f"  -> 회귀분석 결과: {len(results_df):,}개 종목")
    
    # ────────────────────────────────────────────────────────────────
    # 2. 팩터 시각화
    # ────────────────────────────────────────────────────────────────
    print("\n[2] 팩터 시각화 생성...")
    
    print("\n  -> 01. 팩터 수익률 시계열")
    plot_factor_timeseries(factors)
    
    print("\n  -> 02. 누적 수익률")
    plot_cumulative_returns(factors)
    
    print("\n  -> 03. 팩터 상관관계")
    plot_factor_correlation(factors)
    
    print("\n  -> 04. 팩터 분포")
    plot_factor_distribution(factors)
    
    print("\n  -> 05. 롤링 팩터 프리미엄")
    plot_rolling_premium(factors)
    
    print("\n  -> 06. 연도별 수익률")
    plot_annual_returns(factors)
    
    # ────────────────────────────────────────────────────────────────
    # 3. 회귀분석 결과 시각화
    # ────────────────────────────────────────────────────────────────
    if results_df is not None:
        print("\n[3] 회귀분석 결과 시각화...")
        
        print("\n  -> 07. Beta 분포")
        plot_beta_distribution(results_df)
        
        print("\n  -> 08. 스타일 맵")
        plot_style_map(results_df)
        
        print("\n  -> 09. Alpha 분석")
        plot_alpha_analysis(results_df)
    
    print("\n" + "="*70)
    print(f"✅ 모든 차트가 {OUTPUT_DIR}에 저장되었습니다!")
    print("="*70)


# ==========================================
# 실행
# ==========================================

if __name__ == '__main__':
    run_all_visualizations()
