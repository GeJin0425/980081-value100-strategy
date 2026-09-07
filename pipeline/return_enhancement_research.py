"""价值100收益优先结构研究：延长持仓、加快再入场、趋势续接与空仓轮动。"""

import argparse
import json
from pathlib import Path

import pandas as pd

from .Ashare import get_price
from .fetch import apply_qfq
from .ma250_transfer_research import (
    CACHE_DIR,
    PARAMS_510880,
    _fee,
    _load_data,
    _normalize_total_return,
    _size,
    add_indicators,
    metrics,
    simulate_transfer,
    trade_summary,
)


OUTPUT_PATH = Path('docs/research/value100-return-enhancement-results.json')
ALT_CACHE = CACHE_DIR / '510880_raw.pkl'
MARKET_CACHE = CACHE_DIR / '000300.pkl'
DIVIDENDS_510880 = [
    ('2026-01-21', 0.1430), ('2025-01-21', 0.1420),
    ('2024-01-23', 0.1310), ('2023-01-16', 0.1380),
    ('2022-01-17', 0.0860), ('2021-01-18', 0.1410),
    ('2020-01-17', 0.1440), ('2019-01-16', 0.0980),
    ('2018-01-23', 0.1090), ('2017-01-23', 0.0910),
    ('2016-01-20', 0.0500), ('2015-01-20', 0.0800),
    ('2014-01-21', 0.0590),
]

WINDOWS = {
    'full_2014': ('2014-01-01', None),
    'train_2018_2022': ('2018-01-01', '2022-12-31'),
    'test_2023': ('2023-01-01', None),
    'pre_revision': ('2014-01-01', '2024-10-28'),
    'current_methodology': ('2024-10-29', None),
}


def _load_510880(refresh=False):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if refresh or not ALT_CACHE.exists():
        raw = get_price('sh510880', frequency='1d', count=5000)
        raw.to_pickle(ALT_CACHE)
    else:
        raw = pd.read_pickle(ALT_CACHE)
    return apply_qfq(raw, DIVIDENDS_510880)


def _load_market(refresh=False):
    if refresh or not MARKET_CACHE.exists():
        market = get_price('sh000300', frequency='1d', count=5000)
        market.to_pickle(MARKET_CACHE)
    else:
        market = pd.read_pickle(MARKET_CACHE)
    return market


def _trend_continuation(row):
    """在原b3区间之上续接强趋势，避免止盈后长期踏空。"""
    if (4.0 < row['deviation'] <= 10.0 and row['ma250_slope'] > 0
            and row['close'] > row['ma20'] and row['rsi'] < 75):
        return 'b4_trend'
    return ''


def _breakout_60(row):
    """60日新高续接；上限限制追涨幅度。"""
    if (row['close'] >= row['prior_high60'] and row['ma250_slope'] > 0
            and row['deviation'] <= 12.0):
        return 'b4_breakout'
    return ''


def _s3_only_in_weak_market(row, rule, entry_level):
    return rule != 's3' or not bool(row['market_above_ma200'])


def _s3_only_in_weak_value_trend(row, rule, entry_level):
    return rule != 's3' or row['ma250_slope'] <= 0


def _s2_s3_only_in_weak_market(row, rule, entry_level):
    return rule not in ('s2', 's3') or not bool(row['market_above_ma200'])


def _skip_s3_for_deep_entries(row, rule, entry_level):
    return rule != 's3' or entry_level not in ('b1', 'b2')


def _skip_s2_s3_for_b1(row, rule, entry_level):
    return rule not in ('s2', 's3') or entry_level != 'b1'


def _evaluate(signal, traded, idle, **kwargs):
    equity, fills, _ = simulate_transfer(signal, traded, idle, **kwargs)
    result = metrics(equity['equity'])
    result.update(trade_summary(equity, fills))
    if len(fills):
        sells = fills[fills['action'] == 'SELL']
        closed_flags = sells['closed'].eq(True)
        result['closed_trades'] = int(closed_flags.sum())
        result['partial_exits'] = int((~closed_flags).sum())
    else:
        result['closed_trades'] = 0
        result['partial_exits'] = 0
    return result


def _core_overlay(signal, traded, idle, off_weight, **strategy_kwargs):
    """信号关闭时仍保留固定价值100核心仓位；调仓在开盘完成。"""
    state, _, _ = simulate_transfer(signal, traded, idle, **strategy_kwargs)
    active = state['shares'] > 0
    if isinstance(off_weight, pd.Series):
        off_weights = off_weight.reindex(signal.index).fillna(0.0).astype(float)
    else:
        off_weights = pd.Series(float(off_weight), index=signal.index)
    cash, risk_units, idle_units = 100000.0, 0, 0
    previous_target = None
    curve = []

    for date in signal.index:
        risk_open, risk_close = float(traded.at[date, 'open']), float(traded.at[date, 'close'])
        idle_ok = (
            date in idle.index and pd.notna(idle.at[date, 'open'])
            and pd.notna(idle.at[date, 'close'])
        )
        target = 1.0 if bool(active.at[date]) else float(off_weights.at[date])
        need_idle_start = previous_target is not None and target < 1 and idle_ok and idle_units == 0
        if previous_target is None or target != previous_target or need_idle_start:
            if risk_units:
                amount = risk_units * risk_open
                cash += amount - _fee(amount)
                risk_units = 0
            if idle_units and idle_ok:
                amount = idle_units * float(idle.at[date, 'open'])
                cash += amount - _fee(amount)
                idle_units = 0
            total_open = cash
            risk_budget = total_open * target
            risk_units = _size(risk_budget, risk_open)
            if risk_units:
                amount = risk_units * risk_open
                cash -= amount + _fee(amount)
            if idle_ok:
                idle_open = float(idle.at[date, 'open'])
                idle_units = _size(cash, idle_open)
                if idle_units:
                    amount = idle_units * idle_open
                    cash -= amount + _fee(amount)
            previous_target = target

        total = cash + risk_units * risk_close
        if idle_units and idle_ok:
            total += idle_units * float(idle.at[date, 'close'])
        curve.append(total)

    equity = pd.Series(curve, index=signal.index)
    result = metrics(equity)
    result['full_risk_holding_pct'] = round(float(active.mean() * 100), 1)
    result['average_off_risk_weight_pct'] = round(float(off_weights[~active].mean() * 100), 1)
    result['average_target_risk_weight_pct'] = round(
        float((active.astype(float) + (~active).astype(float) * off_weights).mean() * 100), 1
    )
    return result


def run_research(refresh=False):
    raw = _load_data(refresh=refresh)
    alt = _load_510880(refresh=refresh)
    market = _load_market(refresh=refresh)
    common = raw['price'].index.intersection(raw['total_return'].index)
    signal = add_indicators(raw['price'].loc[common])
    signal['prior_high60'] = signal['close'].shift(1).rolling(60).max()
    market_close = market['close'].reindex(common).ffill()
    signal['market_above_ma200'] = market_close >= market_close.rolling(200).mean()
    traded = _normalize_total_return(raw['total_return'].loc[common])
    bonds = raw['idle'].reindex(common)
    bond_range = (bonds.index >= raw['idle'].index[0]) & (bonds.index <= raw['idle'].index[-1])
    bonds.loc[bond_range, ['open', 'close']] = bonds.loc[bond_range, ['open', 'close']].ffill()
    dividend_alt = alt.reindex(common)
    alt_range = (dividend_alt.index >= alt.index[0]) & (dividend_alt.index <= alt.index[-1])
    dividend_alt.loc[alt_range, ['open', 'close']] = (
        dividend_alt.loc[alt_range, ['open', 'close']].ffill()
    )

    p0 = dict(PARAMS_510880)
    p0['cooldown'] = 0
    p5 = dict(PARAMS_510880)
    p5['cooldown'] = 5
    variants = {
        'baseline': {},
        'no_s2_s3': {'disabled_rules': ('s2', 's3')},
        'cooldown_5': {'params': p5},
        'cooldown_0': {'params': p0},
        'no_s2_s3_cooldown_0': {'params': p0, 'disabled_rules': ('s2', 's3')},
        'trend_continuation': {'supplemental_entry': _trend_continuation},
        'breakout_60': {'supplemental_entry': _breakout_60},
        'trend_continuation_no_s2_s3': {
            'disabled_rules': ('s2', 's3'), 'supplemental_entry': _trend_continuation,
        },
        's3_only_weak_market': {'exit_guard': _s3_only_in_weak_market},
        's3_only_weak_value_trend': {'exit_guard': _s3_only_in_weak_value_trend},
        's2_s3_only_weak_market': {'exit_guard': _s2_s3_only_in_weak_market},
        'skip_s3_for_b1_b2': {'exit_guard': _skip_s3_for_deep_entries},
        'skip_s2_s3_for_b1': {'exit_guard': _skip_s2_s3_for_b1},
        'half_s2': {'partial_exit_rules': {'s2': 0.50}},
        'half_s3': {'partial_exit_rules': {'s3': 0.50}},
        'half_s2_s3': {'partial_exit_rules': {'s2': 0.50, 's3': 0.50}},
    }

    results = {}
    for window, (start, end) in WINDOWS.items():
        s, t = signal.loc[start:end], traded.loc[start:end]
        b, d = bonds.loc[start:end], dividend_alt.loc[start:end]
        if len(s) < 60:
            continue
        window_results = {
            name: _evaluate(s, t, b, **kwargs)
            for name, kwargs in variants.items()
        }
        # 空仓期全仓持有510880，单独列为资产轮动而非价值100因子。
        window_results['idle_rotate_510880'] = _evaluate(s, t, d)
        window_results['no_s2_s3_idle_rotate_510880'] = _evaluate(
            s, t, d, disabled_rules=('s2', 's3'),
        )
        window_results['core_25'] = _core_overlay(s, t, b, 0.25)
        window_results['core_50'] = _core_overlay(s, t, b, 0.50)
        window_results['no_s2_s3_core_25'] = _core_overlay(
            s, t, b, 0.25, disabled_rules=('s2', 's3'),
        )
        window_results['no_s3_core_25'] = _core_overlay(
            s, t, b, 0.25, disabled_rules=('s3',),
        )
        window_results['no_s2_s3_core_50'] = _core_overlay(
            s, t, b, 0.50, disabled_rules=('s2', 's3'),
        )
        # 趋势状态在收盘后才知道，因此下一交易日开盘才改变核心仓位。
        own_trend_core = s['ma250_slope'].gt(0).shift(1, fill_value=False).astype(float) * 0.25
        market_trend_core = (
            s['market_above_ma200'].eq(True).shift(1, fill_value=False).astype(float) * 0.25
        )
        window_results['dynamic_core_25_value_trend'] = _core_overlay(
            s, t, b, own_trend_core,
        )
        window_results['dynamic_core_25_market_trend'] = _core_overlay(
            s, t, b, market_trend_core,
        )
        window_results['no_s2_s3_dynamic_core_25_market_trend'] = _core_overlay(
            s, t, b, market_trend_core, disabled_rules=('s2', 's3'),
        )
        window_results['no_s3_dynamic_core_25_market_trend'] = _core_overlay(
            s, t, b, market_trend_core, disabled_rules=('s3',),
        )
        window_results['half_s3_dynamic_core_25_market_trend'] = _core_overlay(
            s, t, b, market_trend_core, partial_exit_rules={'s3': 0.50},
        )
        window_results['half_s2_s3_dynamic_core_25_market_trend'] = _core_overlay(
            s, t, b, market_trend_core,
            partial_exit_rules={'s2': 0.50, 's3': 0.50},
        )
        results[window] = {
            'start': str(s.index[0].date()),
            'end': str(s.index[-1].date()),
            'variants': window_results,
        }

    output = {
        'description': '价值100收益优先结构研究；固定候选，不搜索阈值',
        'warning': '510880空仓轮动改变了资产配置和风险，不是单一因子增强',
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
