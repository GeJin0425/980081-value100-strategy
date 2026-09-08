"""159263成交量与ETF份额因子研究；所有信号下一交易日开盘执行。"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .Ashare import get_price
from .indicators import add_indicators
from .ma250_transfer_research import (
    CACHE_DIR, FEE_RATE, LOT_SIZE, MIN_FEE, _load_data,
    _normalize_total_return, simulate_transfer,
)
from .share_flow import add_share_flow_indicators, fetch_szse_share_history


RESEARCH_CACHE = CACHE_DIR / 'volume_share'
OUTPUT_PATH = Path('docs/research/value100-volume-share-results.json')


def _fee(amount):
    return max(amount * FEE_RATE, MIN_FEE) if amount else 0.0


def _size(cash, price):
    units = int(cash / price / LOT_SIZE) * LOT_SIZE
    while units and units * price + _fee(units * price) > cash:
        units -= LOT_SIZE
    return max(0, units)


def simulate_state(frame, signal, initial_target=False):
    """按收盘状态信号在下一交易日开盘切换159263/现金。"""
    signal = signal.reindex(frame.index)
    cash, units, target = 100000.0, 0, bool(initial_target)
    curve, positions, actions = [], [], []
    for i, (date, row) in enumerate(frame.iterrows()):
        if i:
            previous_signal = signal.iloc[i - 1]
            if pd.notna(previous_signal):
                target = bool(previous_signal)
        price = float(row['open'])
        if target and units == 0:
            units = _size(cash, price)
            if units:
                amount = units * price
                cash -= amount + _fee(amount)
                actions.append({'date': str(date.date()), 'action': 'BUY'})
        elif not target and units:
            amount = units * price
            cash += amount - _fee(amount)
            units = 0
            actions.append({'date': str(date.date()), 'action': 'SELL'})
        curve.append(cash + units * float(row['close']))
        positions.append(units > 0)
    return (
        pd.Series(curve, index=frame.index, name='equity'),
        pd.Series(positions, index=frame.index, name='position'),
        actions,
    )


def _metrics(equity, position, actions, start):
    eq = equity.loc[start:]
    pos = position.loc[start:]
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    daily = eq.pct_change().dropna()
    base = float(eq.iloc[0])
    std = daily.std()
    return {
        'start': str(eq.index[0].date()), 'end': str(eq.index[-1].date()),
        'annualized_pct': round(float(((eq.iloc[-1] / base) ** (1 / years) - 1) * 100), 2),
        'total_return_pct': round(float((eq.iloc[-1] / base - 1) * 100), 2),
        'max_drawdown_pct': round(float((eq / eq.cummax() - 1).min() * 100), 2),
        'sharpe': round(float((daily.mean() * 252 - 0.02) / (std * np.sqrt(252))), 2)
        if std > 0 else None,
        'holding_pct': round(float(pos.mean() * 100), 1),
        'transactions': sum(pd.Timestamp(item['date']) >= pd.Timestamp(start) for item in actions),
    }


def _load_market_data(refresh=False):
    RESEARCH_CACHE.mkdir(parents=True, exist_ok=True)
    etf_path = RESEARCH_CACHE / '159263.pkl'
    shares_path = RESEARCH_CACHE / '159263_shares.pkl'
    if refresh or not etf_path.exists():
        get_price('sz159263', count=1000, frequency='1d').to_pickle(etf_path)
    if refresh or not shares_path.exists():
        fetch_szse_share_history(start='2025-07-01').to_pickle(shares_path)
    return pd.read_pickle(etf_path), pd.read_pickle(shares_path)


def run_research(refresh=False):
    etf, shares = _load_market_data(refresh)
    etf = etf.sort_index()[~etf.sort_index().index.duplicated(keep='last')]
    flow = add_share_flow_indicators(shares)
    data = etf.join(flow, how='left')
    if data.loc[shares.index.min():, 'shares'].isna().any():
        missing = data.index[data.loc[:, 'shares'].isna() & (data.index >= shares.index.min())]
        raise ValueError(f'深交所份额缺少{len(missing)}个159263交易日')

    states = {'buy_hold': pd.Series(True, index=data.index)}
    for short, long in ((3, 10), (5, 20), (10, 30), (10, 50), (20, 60)):
        volume_short = data['volume'].rolling(short).mean()
        volume_long = data['volume'].rolling(long).mean()
        share_short = data['shares'].rolling(short).mean()
        share_long = data['shares'].rolling(long).mean()
        states[f'volume_ma_{short}_{long}'] = (volume_short > volume_long).where(volume_long.notna())
        states[f'share_ma_{short}_{long}'] = (share_short > share_long).where(share_long.notna())
    states['share_flow_5_positive'] = data['share_flow_5'].gt(0).where(data['share_flow_5'].notna())
    states['share_flow_20_positive'] = data['share_flow_20'].gt(0).where(data['share_flow_20'].notna())
    states['share_volume_ma_5_20'] = states['share_ma_5_20'] & states['volume_ma_5_20']

    raw = _load_data(refresh=False)
    common = raw['price'].index.intersection(raw['total_return'].index)
    index_signal = add_indicators(raw['price'].loc[common])
    proxy = _normalize_total_return(raw['total_return'].loc[common])
    account, _, _ = simulate_transfer(
        index_signal.loc['2014-01-01':], proxy.loc['2014-01-01':], None,
    )
    actual = account['shares'].gt(0)
    ma_signal = actual.shift(-1, fill_value=bool(actual.iloc[-1])).reindex(data.index).ffill()
    states['ma250_baseline'] = ma_signal
    states['ma250_and_share_ma_5_20'] = ma_signal & states['share_ma_5_20']
    states['ma250_and_share_flow_20_positive'] = ma_signal & states['share_flow_20_positive']
    states['ma250_and_volume_ma_5_20'] = ma_signal & states['volume_ma_5_20']
    states['ma250_or_share_ma_5_20'] = ma_signal | states['share_ma_5_20']

    start = max(
        states['share_ma_5_20'].first_valid_index(),
        states['volume_ma_5_20'].first_valid_index(),
    )
    results = {}
    for name, state in states.items():
        equity, position, actions = simulate_state(
            data, state, initial_target=(name == 'buy_hold'),
        )
        results[name] = _metrics(equity, position, actions, start)

    payload = {
        'description': '159263官方日度份额与成交量因子；收盘信号，次日开盘成交',
        'sample': {
            'start': str(start.date()), 'end': str(data.index[-1].date()),
            'sessions': int(len(data.loc[start:])),
            'share_source': '深圳证券交易所基金规模日频数据（基金规模(份)）',
            'share_first_million': round(float(data['shares'].dropna().iloc[0] / 1e6), 1),
            'share_last_million': round(float(data['shares'].dropna().iloc[-1] / 1e6), 1),
            'flow_z20_first_valid_date': str(data['flow_z20'].first_valid_index().date()),
            'flow_z20_valid_sessions': int(data['flow_z20'].notna().sum()),
        },
        'latest': {
            'date': str(data.index[-1].date()),
            'shares_million': round(float(data['shares'].iloc[-1] / 1e6), 1),
            'share_flow_5_pct': round(float(data['share_flow_5'].iloc[-1] * 100), 2),
            'share_flow_20_pct': round(float(data['share_flow_20'].iloc[-1] * 100), 2),
            'flow_z20': round(float(data['flow_z20'].iloc[-1]), 2),
            'share_ma_5_above_20': bool(states['share_ma_5_20'].iloc[-1]),
            'volume_ma_5_above_20': bool(states['volume_ma_5_20'].iloc[-1]),
        },
        'results': results,
    }
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--refresh', action='store_true')
    parser.add_argument('--output', type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    payload = run_research(args.refresh)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
