"""将MA250规则迁移到980081，使用次日开盘成交做描述性研究。

信号来自980081价格指数，持仓收益使用480081全收益指数归一化后的合成单位；因此结果
用于判断规则迁移性，不代表159263真实成交。ETF份额流仍未进入正式策略。
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .fetch import fetch_480081_daily, fetch_511260_qfq, fetch_980081_daily
from .indicators import add_indicators


PARAMS_510880 = dict(
    b1=-1.67,
    b2=1.0,
    b2r=31.67,
    b3lo=0.0,
    b3hi=4.0,
    s1=14.0,
    s2=5.0,
    s2r=77.5,
    s3pk=6.0,
    s3dp=2.33,
    s4pr=3.5,
    s4r=67.5,
    cooldown=10,
)

# 980081训练期稳健调优候选A。参数只用2014--2022年训练窗口筛选，
# 2023年以后及现行编制方法区间只做样本外验证；保留上面的510880参数作对照。
PARAMS_VALUE100_TUNED = dict(
    b1=-1.67,
    b2=1.5,
    b2r=32.0,
    b3lo=0.0,
    b3hi=6.0,
    s1=12.0,
    s2=6.0,
    s2r=80.0,
    s3pk=4.0,
    s3dp=1.5,
    s4pr=4.5,
    s4r=65.0,
    cooldown=10,
)

INITIAL = 100000.0
FEE_RATE = 0.00005
MIN_FEE = 0.5
LOT_SIZE = 100
CACHE_DIR = Path('tuning_results/ma250_transfer')
OUTPUT_PATH = Path('docs/research/ma250-transfer-results.json')


def _fee(notional, rate=FEE_RATE, minimum=MIN_FEE):
    return max(notional * rate, minimum) if notional else 0.0


def _size(budget, price, lot_size=LOT_SIZE, rate=FEE_RATE, minimum=MIN_FEE):
    units = max(0, int(budget / price / lot_size) * lot_size)
    while units and units * price + _fee(units * price, rate, minimum) > budget + 1e-9:
        units -= lot_size
    return units


def _decision(row, prev, holding, entry_price, trade_close, max_dev, cooled_down,
              params=PARAMS_510880, disabled_rules=frozenset(), entry_guard=None,
              supplemental_entry=None, exit_guard=None, entry_level=''):
    if pd.isna(row['ma250']) or pd.isna(row['rsi']):
        return 0, '', max_dev
    dev, rsi = float(row['deviation']), float(row['rsi'])
    if not holding:
        if not cooled_down:
            return 0, '', max_dev
        level = ''
        if dev < params['b1']:
            level = 'b1'
        elif dev < params['b2'] and rsi < params['b2r']:
            level = 'b2'
        elif (params['b3lo'] <= dev <= params['b3hi'] and row['ma250_slope'] > 0
                and row['close'] > row['ma10']):
            level = 'b3'
        elif supplemental_entry is not None:
            level = supplemental_entry(row) or ''
        if not level or level in disabled_rules:
            return 0, '', max_dev
        if entry_guard is not None and not bool(entry_guard(row, level)):
            return 0, '', max_dev
        return 1, level, dev

    max_dev = max(max_dev, dev)
    profit = (trade_close / entry_price - 1) * 100

    def exit_enabled(rule):
        return (
            rule not in disabled_rules
            and (exit_guard is None or bool(exit_guard(row, rule, entry_level)))
        )

    if dev >= params['s1'] and exit_enabled('s1'):
        return -1, f'硬上限:{dev:.1f}%', max_dev
    if dev >= params['s2'] and rsi >= params['s2r'] and exit_enabled('s2'):
        return -1, f'RSI确认:RSI={rsi:.0f},偏离{dev:.1f}%', max_dev
    if (max_dev >= params['s3pk'] and dev < max_dev - params['s3dp']
            and exit_enabled('s3')):
        return -1, f'偏离回落:{max_dev:.1f}%→{dev:.1f}%', max_dev
    if (profit >= params['s4pr'] and rsi < params['s4r'] <= prev['rsi']
            and exit_enabled('s4')):
        return -1, f'RSI下穿{params["s4r"]:.0f}:+{profit:.1f}%', max_dev
    return 0, '', max_dev


def simulate_transfer(signal_data, trade_data, idle=None, *, params=PARAMS_510880,
                      initial=INITIAL, fee_rate=FEE_RATE, min_fee=MIN_FEE,
                      lot_size=LOT_SIZE, disabled_rules=(), entry_guard=None,
                      supplemental_entry=None, exit_guard=None,
                      partial_exit_rules=None):
    """收盘用980081生成信号，下一交易日开盘买卖480081合成单位。"""
    if signal_data.empty:
        raise ValueError('empty signal history')
    if not signal_data.index.equals(trade_data.index):
        raise ValueError('signal and trade dates must align')
    required_signal = {'open', 'close', 'ma10', 'ma250', 'ma250_slope', 'deviation', 'rsi'}
    required_trade = {'open', 'close'}
    if missing := required_signal - set(signal_data.columns):
        raise ValueError(f'missing signal fields: {sorted(missing)}')
    if missing := required_trade - set(trade_data.columns):
        raise ValueError(f'missing trade fields: {sorted(missing)}')

    cash, shares, bonds = float(initial), 0, 0
    pending = None
    entry_price, entry_date, entry_level, max_dev = 0.0, None, '', 0.0
    last_sell = -999
    bond_target = False
    partial_exit_rules = partial_exit_rules or {}
    partial_fired = set()
    fills, curve, signals = [], [], []

    def trade_fee(notional):
        return _fee(notional, fee_rate, min_fee)

    def trade_size(budget, price):
        return _size(budget, price, lot_size, fee_rate, min_fee)

    for i, date in enumerate(signal_data.index):
        signal_row = signal_data.loc[date]
        trade_row = trade_data.loc[date]
        idle_row = None
        if idle is not None and date in idle.index:
            candidate = idle.loc[date]
            if pd.notna(candidate.get('open')) and pd.notna(candidate.get('close')):
                idle_row = candidate

        if pending is not None:
            if pending['action'] == 'BUY' and shares == 0:
                if bonds and idle_row is not None:
                    amount = bonds * float(idle_row['open'])
                    cash += amount - trade_fee(amount)
                    bonds = 0
                price = float(trade_row['open'])
                units = trade_size(cash, price)
                if units:
                    amount = units * price
                    cash -= amount + trade_fee(amount)
                    shares = units
                    bond_target = False
                    partial_fired = set()
                    entry_price, entry_date, entry_level, max_dev = (
                        price, date, pending['reason'], pending['deviation']
                    )
                    fills.append(dict(
                        signal_date=pending['signal_date'], date=date, action='BUY',
                        price=price, shares=units, buy_level=pending['reason'],
                    ))
            elif pending['action'] == 'SELL' and shares:
                price = float(trade_row['open'])
                shares_before = shares
                fraction = float(pending.get('fraction', 1.0))
                units = shares if fraction >= 1 else max(
                    lot_size, int(shares * fraction / lot_size) * lot_size,
                )
                units = min(units, shares)
                amount = units * price
                cash += amount - trade_fee(amount)
                shares -= units
                closed = shares == 0
                fills.append(dict(
                    signal_date=pending['signal_date'], date=date, action='SELL',
                    price=price, shares=units, fraction=round(units / shares_before, 4),
                    closed=closed,
                    pnl_pct=(price / entry_price - 1) * 100,
                    hold_days=(date - entry_date).days,
                    reason=pending['reason'],
                ))
                if closed:
                    entry_price, entry_level, last_sell = 0.0, '', i
                else:
                    partial_fired.add(pending.get('rule', ''))
                bond_target = True
            pending = None

        if bond_target and idle_row is not None:
            price = float(idle_row['open'])
            units = trade_size(cash, price)
            if units:
                amount = units * price
                cash -= amount + trade_fee(amount)
                bonds += units

        if i:
            action, reason, max_dev = _decision(
                signal_row,
                signal_data.iloc[i - 1],
                shares > 0,
                entry_price,
                float(trade_row['close']),
                max_dev,
                i - last_sell >= params['cooldown'],
                params,
                frozenset(disabled_rules) | partial_fired,
                entry_guard,
                supplemental_entry,
                exit_guard,
                entry_level,
            )
            if action:
                sell_rule = ''
                if action == -1:
                    prefixes = {
                        '硬上限': 's1', 'RSI确认': 's2',
                        '偏离回落': 's3', 'RSI下穿': 's4',
                    }
                    sell_rule = next(
                        (rule for prefix, rule in prefixes.items() if reason.startswith(prefix)), ''
                    )
                pending = dict(
                    action='BUY' if action == 1 else 'SELL',
                    signal_date=date,
                    reason=reason,
                    deviation=float(signal_row['deviation']),
                    rule=sell_rule,
                    fraction=float(partial_exit_rules.get(sell_rule, 1.0)),
                )
                signals.append(dict(
                    date=date, action=pending['action'], reason=reason,
                ))

        total = cash + shares * float(trade_row['close'])
        if bonds and idle_row is not None:
            total += bonds * float(idle_row['close'])
        curve.append(dict(date=date, equity=total, cash=cash, shares=shares, bonds=bonds))

    return (
        pd.DataFrame(curve).set_index('date'),
        pd.DataFrame(fills),
        pd.DataFrame(signals),
    )


def buy_and_hold(trade_data, *, initial=INITIAL, fee_rate=FEE_RATE,
                 min_fee=MIN_FEE, lot_size=LOT_SIZE):
    first_open = float(trade_data.iloc[0]['open'])
    units = _size(initial, first_open, lot_size, fee_rate, min_fee)
    amount = units * first_open
    cash = initial - amount - _fee(amount, fee_rate, min_fee)
    return pd.Series(cash + units * trade_data['close'], index=trade_data.index, name='equity')


def metrics(equity, initial=INITIAL):
    if len(equity) < 60:
        return None
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    daily = equity.pct_change().dropna()
    drawdown = equity / equity.cummax().clip(lower=initial) - 1
    annualized = (equity.iloc[-1] / initial) ** (1 / years) - 1
    std = daily.std()
    return dict(
        annualized_pct=round(float(annualized * 100), 2),
        total_return_pct=round(float((equity.iloc[-1] / initial - 1) * 100), 2),
        max_drawdown_pct=round(float(drawdown.min() * 100), 2),
        sharpe=round(float((daily.mean() * 252 - 0.02) / (std * np.sqrt(252))), 2)
        if std > 0 else None,
        final_equity=round(float(equity.iloc[-1]), 2),
    )


def trade_summary(equity, fills):
    buys = fills[fills['action'] == 'BUY'] if len(fills) else pd.DataFrame()
    sells = fills[fills['action'] == 'SELL'] if len(fills) else pd.DataFrame()
    closed = sells[sells.get('closed', True) == True] if len(sells) else sells
    reason_counts = {}
    if len(sells):
        for label in ('硬上限', 'RSI确认', '偏离回落', 'RSI下穿'):
            count = int(sells['reason'].fillna('').str.startswith(label).sum())
            if count:
                reason_counts[label] = count
    return {
        'holding_pct': round(float((equity['shares'] > 0).mean() * 100), 1),
        'buy_level_counts': {
            str(key): int(value) for key, value in buys['buy_level'].value_counts().items()
        } if len(buys) else {},
        'sell_reason_counts': reason_counts,
        'win_rate_pct': round(float((closed['pnl_pct'] > 0).mean() * 100), 1)
        if len(closed) else None,
        'avg_trade_pnl_pct': round(float(closed['pnl_pct'].mean()), 2) if len(closed) else None,
        'median_hold_days': round(float(closed['hold_days'].median()), 1) if len(closed) else None,
    }


def _normalize_total_return(frame):
    out = frame[['open', 'close']].copy()
    scale = 10.0 / float(out['close'].iloc[0])
    return out * scale


def _load_data(refresh=False):
    paths = {
        'price': CACHE_DIR / '980081.pkl',
        'total_return': CACHE_DIR / '480081.pkl',
        'idle': CACHE_DIR / '511260.pkl',
    }
    if not refresh and all(path.exists() for path in paths.values()):
        return {name: pd.read_pickle(path) for name, path in paths.items()}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    data = {
        'price': fetch_980081_daily(),
        'total_return': fetch_480081_daily(),
        'idle': fetch_511260_qfq(count=2500),
    }
    for name, frame in data.items():
        frame.to_pickle(paths[name])
    return data


def run_research(refresh=False):
    raw = _load_data(refresh=refresh)
    common = raw['price'].index.intersection(raw['total_return'].index)
    signal = add_indicators(raw['price'].loc[common])
    traded = _normalize_total_return(raw['total_return'].loc[common])
    idle = raw['idle'].reindex(common)
    idle_range = (idle.index >= raw['idle'].index[0]) & (idle.index <= raw['idle'].index[-1])
    idle_missing = int(idle.loc[idle_range, ['open', 'close']].isna().any(axis=1).sum())
    idle.loc[idle_range, ['open', 'close']] = idle.loc[idle_range, ['open', 'close']].ffill()

    windows = {
        'full_2014': ('2014-01-01', None),
        'train_2018_2022': ('2018-01-01', '2022-12-31'),
        'test_2023': ('2023-01-01', None),
        'compare_2022_01_28': ('2022-01-28', None),
        'pre_revision': ('2014-01-01', '2024-10-28'),
        'current_methodology': ('2024-10-29', None),
    }
    results = {}
    for name, (start, end) in windows.items():
        s = signal.loc[start:end]
        t = traded.reindex(s.index)
        i = idle.reindex(s.index)
        if len(s) < 60:
            continue
        eq_bonds, fills_bonds, _ = simulate_transfer(s, t, i)
        eq_cash, fills_cash, _ = simulate_transfer(s, t, None)
        hold = buy_and_hold(t)
        results[name] = {
            'start': str(s.index[0].date()),
            'end': str(s.index[-1].date()),
            'ma250_with_bonds': {
                **metrics(eq_bonds['equity']),
                **trade_summary(eq_bonds, fills_bonds),
                'closed_trades': int((fills_bonds.get('action') == 'SELL').sum())
                if len(fills_bonds) else 0,
                'open_position': bool(eq_bonds.iloc[-1]['shares'] > 0),
            },
            'ma250_with_cash': {
                **metrics(eq_cash['equity']),
                **trade_summary(eq_cash, fills_cash),
                'closed_trades': int((fills_cash.get('action') == 'SELL').sum())
                if len(fills_cash) else 0,
                'open_position': bool(eq_cash.iloc[-1]['shares'] > 0),
            },
            'buy_hold_480081': metrics(hold),
        }

    output = {
        'description': '510880固定MA250参数迁移到980081；无份额流，不选参',
        'execution': '980081收盘信号，次日480081合成单位开盘成交，100单位整手',
        'methodology_revision_date': '2024-10-29',
        'params_510880': PARAMS_510880,
        'data': {
            'price_start': str(signal.index[0].date()),
            'price_end': str(signal.index[-1].date()),
            'idle_start': str(raw['idle'].index[0].date()),
            'idle_end': str(raw['idle'].index[-1].date()),
            'idle_missing_sessions_forward_filled': idle_missing,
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
