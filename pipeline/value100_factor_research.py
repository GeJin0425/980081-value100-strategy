"""价值100规则消融与候选因子筛选。

所有阈值事先固定；每次只改一个条件。结果用于研究，不构成投资建议。
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .Ashare import get_price
from .factor_strategy import _rolling_percentile
from .fetch import derive_trailing_div_yield, fetch_cn10y
from .ma250_transfer_research import (
    CACHE_DIR,
    _load_data,
    _normalize_total_return,
    add_indicators,
    metrics,
    simulate_transfer,
    trade_summary,
)


OUTPUT_PATH = Path('docs/research/value100-factor-screen-results.json')
BENCHMARK_CACHE = CACHE_DIR / '000300.pkl'
RATE_CACHE = CACHE_DIR / 'cn10y.pkl'

WINDOWS = {
    'full_2014': ('2014-01-01', None),
    'train_2018_2022': ('2018-01-01', '2022-12-31'),
    'test_2023': ('2023-01-01', None),
    'pre_revision': ('2014-01-01', '2024-10-28'),
    'current_methodology': ('2024-10-29', None),
}


def _load_auxiliary(refresh=False):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if refresh or not BENCHMARK_CACHE.exists():
        benchmark = get_price('sh000300', frequency='1d', count=5000)
        benchmark.to_pickle(BENCHMARK_CACHE)
    else:
        benchmark = pd.read_pickle(BENCHMARK_CACHE)
    if refresh or not RATE_CACHE.exists():
        rate = fetch_cn10y(start='2013-01-01')
        rate.to_pickle(RATE_CACHE)
    else:
        rate = pd.read_pickle(RATE_CACHE)
    return benchmark, rate


def build_research_features(signal, total_return, benchmark, rate):
    """只用当日及以前数据构造候选因子。"""
    out = signal.copy()
    ret = out['close'].pct_change()
    vol20 = ret.rolling(20).std() * np.sqrt(252)
    out['vol_rank_3y'] = _rolling_percentile(vol20, 756, 252)
    out['vol20_over_vol60'] = vol20 / (ret.rolling(60).std() * np.sqrt(252))

    market = benchmark['close'].reindex(out.index).ffill()
    out['market_above_ma200'] = market >= market.rolling(200).mean()
    out['relative_strength_60'] = (
        out['close'].pct_change(60) - market.pct_change(60)
    )

    div_yield = derive_trailing_div_yield(
        out['close'], total_return['close'].reindex(out.index), window=252,
    )
    out['dividend_yield_pct'] = _rolling_percentile(div_yield, 1260, 252)
    aligned_rate = rate.reindex(out.index).ffill()
    if len(rate.dropna()):
        aligned_rate.loc[aligned_rate.index > rate.dropna().index[-1]] = np.nan
    out['yield_spread'] = div_yield - aligned_rate
    out['rate_change_20'] = aligned_rate.diff(20)
    return out


def _guard(column, predicate, levels=('b2', 'b3')):
    selected = frozenset(levels)

    def apply(row, level):
        if level not in selected:
            return True
        value = row.get(column)
        return pd.notna(value) and bool(predicate(value))

    return apply


FACTOR_SPECS = {
    # 保留深跌b1抄底，过滤较温和的b2/b3入场。
    'low_volatility': ('vol_rank_3y', lambda x: x <= 0.80),
    'volatility_contraction': ('vol20_over_vol60', lambda x: x <= 1.0),
    'market_trend': ('market_above_ma200', bool),
    'relative_strength_60': ('relative_strength_60', lambda x: x >= 0.0),
    'dividend_yield_upper_half': ('dividend_yield_pct', lambda x: x >= 0.50),
    'positive_yield_spread': ('yield_spread', lambda x: x >= 0.0),
    'rates_not_rising_20d': ('rate_change_20', lambda x: x <= 0.0),
}

# 仅验证由单项消融自然导出的少量结构性版本，不搜索阈值。
CANDIDATE_SPECS = {
    'let_winners_run': {'disabled_rules': ('s2',)},
    'remove_pullback_exit': {'disabled_rules': ('s3',)},
    'simpler_exits': {'disabled_rules': ('s2', 's3')},
    'deep_and_oversold_only': {'disabled_rules': ('b3',)},
    'market_regime_defense': {'factor': 'market_trend'},
    'market_defense_let_winners_run': {
        'disabled_rules': ('s2',), 'factor': 'market_trend',
    },
}


def _evaluate(signal, traded, idle, *, disabled_rules=(), entry_guard=None):
    equity, fills, _ = simulate_transfer(
        signal, traded, idle, disabled_rules=disabled_rules, entry_guard=entry_guard,
    )
    result = metrics(equity['equity'])
    result.update(trade_summary(equity, fills))
    result['closed_trades'] = int((fills.get('action') == 'SELL').sum()) if len(fills) else 0
    return result


def run_research(refresh=False):
    raw = _load_data(refresh=refresh)
    benchmark, rate = _load_auxiliary(refresh=refresh)
    common = raw['price'].index.intersection(raw['total_return'].index)
    signal = add_indicators(raw['price'].loc[common])
    signal = build_research_features(signal, raw['total_return'].loc[common], benchmark, rate)
    traded = _normalize_total_return(raw['total_return'].loc[common])
    idle = raw['idle'].reindex(common)
    in_range = (idle.index >= raw['idle'].index[0]) & (idle.index <= raw['idle'].index[-1])
    idle.loc[in_range, ['open', 'close']] = idle.loc[in_range, ['open', 'close']].ffill()

    results = {}
    for window, (start, end) in WINDOWS.items():
        s, t, i = signal.loc[start:end], traded.loc[start:end], idle.loc[start:end]
        if len(s) < 60:
            continue
        baseline = _evaluate(s, t, i)
        ablations = {
            rule: _evaluate(s, t, i, disabled_rules=(rule,))
            for rule in ('b1', 'b2', 'b3', 's1', 's2', 's3', 's4')
        }
        factors = {
            name: _evaluate(s, t, i, entry_guard=_guard(column, predicate))
            for name, (column, predicate) in FACTOR_SPECS.items()
        }
        candidates = {}
        for name, spec in CANDIDATE_SPECS.items():
            guard = None
            if factor_name := spec.get('factor'):
                column, predicate = FACTOR_SPECS[factor_name]
                guard = _guard(column, predicate)
            candidates[name] = _evaluate(
                s, t, i,
                disabled_rules=spec.get('disabled_rules', ()),
                entry_guard=guard,
            )
        results[window] = {
            'start': str(s.index[0].date()),
            'end': str(s.index[-1].date()),
            'baseline': baseline,
            'rule_ablation': ablations,
            'single_factor_filters': factors,
            'structural_candidates': candidates,
        }

    output = {
        'description': '价值100固定MA250规则消融及单因子筛选；不做参数搜索',
        'factor_scope': '候选因子仅过滤b2/b3，深跌b1保持无条件；信号当日收盘已知，次日开盘成交',
        'factor_thresholds': {
            'low_volatility': '20日波动率的3年分位 <= 80%',
            'volatility_contraction': '20日波动率 <= 60日波动率',
            'market_trend': '沪深300 >= MA200',
            'relative_strength_60': '价值100近60日收益 >= 沪深300',
            'dividend_yield_upper_half': '自身近一年股息率处于5年滚动分位上半区',
            'positive_yield_spread': '近一年股息率 >= 中国10年国债收益率',
            'rates_not_rising_20d': '中国10年国债收益率20日变化 <= 0',
        },
        'results': results,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args()
    print(json.dumps(run_research(refresh=args.refresh), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
