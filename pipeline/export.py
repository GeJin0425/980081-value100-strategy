"""生成线上 dashboard 的 data.json。

看板使用980081训练期调优候选A：980081收盘生成信号，下一交易日开盘成交480081
全收益合成单位，空仓配置511260。原510880固定参数保留在研究结果中作对照。
"""

import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from .fetch import fetch_480081_daily, fetch_511260_qfq, fetch_980081_daily
from .indicators import add_indicators
from .ma250_transfer_research import (
    PARAMS_VALUE100_TUNED,
    _normalize_total_return,
    buy_and_hold,
    metrics as transfer_metrics,
    simulate_transfer,
    trade_summary,
)

DISPLAY_START = '2018-01-01'
FULL_START = '2014-01-01'
TRAIN_START = '2018-01-01'
TRAIN_END = '2022-12-31'
TEST_START = '2023-01-01'
TEST_END = '2026-12-31'
REVISION_DATE = '2024-10-29'
FEE_RATE = 0.00005
FEE_MIN = 0.5


# 兼容旧MA250调优工具。
def compute_stats(df2, eq2, sells, hold_series=None):
    first_equity = eq2['equity'].iloc[0]
    final = eq2['equity'].iloc[-1]
    years = (eq2.index[-1] - eq2.index[0]).days / 365.25
    ann = ((final / first_equity) ** (1 / years) - 1) * 100
    dd_series = (eq2['equity'] - eq2['equity'].cummax()) / eq2['equity'].cummax() * 100
    max_dd = dd_series.min()
    dr = eq2['equity'].pct_change().dropna()
    sharpe = (dr.mean() * 252 - 0.02) / (dr.std() * np.sqrt(252))
    n_trades = len(sells)
    win_rate = (sells['pnl_pct'] > 0).mean() * 100 if n_trades > 0 else 0.0
    avg_pnl = sells['pnl_pct'].mean() if n_trades > 0 else 0.0
    bh_close = hold_series if hold_series is not None else df2['close']
    bh_ret = (bh_close.iloc[-1] / bh_close.iloc[0] - 1) * 100
    bh_ann = ((1 + bh_ret / 100) ** (1 / years) - 1) * 100
    stats = {
        'annualized_pct': round(float(ann), 1),
        'max_drawdown_pct': round(float(max_dd), 1),
        'sharpe': round(float(sharpe), 2),
        'win_rate_pct': round(float(win_rate), 0),
        'trade_count': int(n_trades),
        'avg_win_pct': round(float(avg_pnl), 1),
        'excess_annualized_pct': round(float(ann - bh_ann), 1),
        'buy_hold_annualized_pct': round(float(bh_ann), 1),
    }
    return stats, dd_series


def compute_holding_pct(buys, sells, df2):
    hold_days = (df2.index[-1] - df2.index[0]).days
    if hold_days <= 0:
        return 0.0
    in_pos_days = 0
    for j in range(min(len(buys), len(sells))):
        in_pos_days += (sells.iloc[j]['date'] - buys.iloc[j]['date']).days
    return round(in_pos_days / hold_days * 100, 0)


def _safe_list(series, ndigits=None):
    s = series.round(ndigits) if ndigits is not None else series
    return [None if pd.isna(v) else float(v) for v in s]


def _align_idle(idle, index):
    aligned = idle.reindex(index).copy()
    if idle.empty:
        return aligned
    inside = (aligned.index >= idle.index[0]) & (aligned.index <= idle.index[-1])
    aligned.loc[inside, ['open', 'close']] = aligned.loc[inside, ['open', 'close']].ffill()
    return aligned


def _closed_trade_count(fills):
    if fills.empty:
        return 0
    sells = fills[fills['action'] == 'SELL']
    return int(sells['closed'].eq(True).sum()) if 'closed' in sells else len(sells)


def _window_result(signal, traded, idle, start, end=None, params=PARAMS_VALUE100_TUNED):
    s = signal.loc[start:end]
    t = traded.reindex(s.index)
    i = idle.reindex(s.index)
    if len(s) < 60:
        return None
    equity, fills, _ = simulate_transfer(s, t, i, params=params)
    hold = buy_and_hold(t)
    result = transfer_metrics(equity['equity'])
    benchmark = transfer_metrics(hold)
    summary = trade_summary(equity, fills)
    result.update({
        'start': str(s.index[0].date()),
        'end': str(s.index[-1].date()),
        'holding_pct': summary['holding_pct'],
        'closed_trades': _closed_trade_count(fills),
        'buy_hold_annualized_pct': benchmark['annualized_pct'],
        'buy_hold_max_drawdown_pct': benchmark['max_drawdown_pct'],
        'excess_annualized_pct': round(
            result['annualized_pct'] - benchmark['annualized_pct'], 2
        ),
    })
    return result


def _latest_pending(signals, latest_date):
    if signals.empty:
        return None
    row = signals.iloc[-1]
    if pd.Timestamp(row['date']) != pd.Timestamp(latest_date):
        return None
    return {'action': row['action'], 'reason': row['reason']}


def build_current_status(signal, equity, signals, traded, idle):
    date = signal.index[-1]
    row = signal.iloc[-1]
    account = equity.iloc[-1]
    total = float(account['equity'])
    risk_value = float(account['shares']) * float(traded.at[date, 'close'])
    bond_value = 0.0
    if account['bonds'] and date in idle.index and pd.notna(idle.at[date, 'close']):
        bond_value = float(account['bonds']) * float(idle.at[date, 'close'])
    risk_weight = risk_value / total if total else 0.0
    bond_weight = bond_value / total if total else 0.0
    pending = _latest_pending(signals, date)

    if pending:
        action_cn = '买入' if pending['action'] == 'BUY' else '卖出'
        signal_text = f'今日收盘触发{action_cn}：{pending["reason"]}；下一交易日开盘执行'
        signal_level = 'buy' if pending['action'] == 'BUY' else 'sell'
        next_action = f'下一交易日开盘{action_cn}'
    elif account['shares'] > 0:
        signal_text = '持有价值100｜等待调优MA250/RSI卖出条件'
        signal_level = 'neutral'
        next_action = '继续持有'
    else:
        signal_text = '持有511260国债｜等待b1/b2/b3买入条件'
        signal_level = 'watch'
        next_action = '继续等待'

    return {
        'date': str(date.date()),
        'price_raw': round(float(row['close']), 3),
        'holding': bool(account['shares'] > 0),
        'position_asset': '价值100全收益代理' if account['shares'] > 0 else '511260十年国债ETF',
        'actual_weight': round(risk_weight, 4),
        'bond_weight': round(bond_weight, 4),
        'cash_weight': round(max(0.0, 1 - risk_weight - bond_weight), 4),
        'ma250': round(float(row['ma250']), 3),
        'deviation_pct': round(float(row['deviation']), 2),
        'ma250_slope_pct': round(float(row['ma250_slope']), 2),
        'rsi': round(float(row['rsi']), 1),
        'next_action': next_action,
        'signal_text': signal_text,
        'signal_level': signal_level,
        'pending': pending,
    }


def build_events(fills, signal):
    events = []
    for _, row in fills.iterrows():
        date = pd.Timestamp(row['date'])
        if date not in signal.index:
            continue
        if row['action'] == 'BUY':
            label = f'买入 {row["buy_level"]}'
            detail = row['buy_level']
        else:
            label = '卖出'
            detail = row.get('reason', '')
        events.append({
            'date': str(date.date()),
            'signal_date': str(pd.Timestamp(row['signal_date']).date()),
            'action': row['action'],
            'label': label,
            'detail': detail,
            'index_price': round(float(signal.at[date, 'close']), 3),
        })
    return events


def build_trades(fills):
    rows = []
    for _, row in fills.iterrows():
        item = {
            'signal_date': str(pd.Timestamp(row['signal_date']).date()),
            'date': str(pd.Timestamp(row['date']).date()),
            'action': row['action'],
            'price': round(float(row['price']), 3),
        }
        if row['action'] == 'BUY':
            item.update({'rule': row['buy_level'], 'pnl_pct': None, 'hold_days': None})
        else:
            item.update({
                'rule': row['reason'],
                'pnl_pct': round(float(row['pnl_pct']), 2),
                'hold_days': int(row['hold_days']),
            })
        rows.append(item)
    return rows


def build_series(signal, equity, traded):
    account = equity.reindex(signal.index)
    risk_value = account['shares'] * traded['close'].reindex(signal.index)
    actual_weight = (risk_value / account['equity']).fillna(0.0).clip(0, 1)
    benchmark = buy_and_hold(traded.reindex(signal.index))
    return {
        'dates': [str(d.date()) for d in signal.index],
        'close': _safe_list(signal['close'], 3),
        'ma250': _safe_list(signal['ma250'], 3),
        'deviation_pct': _safe_list(signal['deviation'], 2),
        'rsi': _safe_list(signal['rsi'], 1),
        'actual_weight': _safe_list(actual_weight, 4),
        'equity_strategy': _safe_list(account['equity'], 2),
        'equity_buyhold': _safe_list(benchmark, 2),
    }


def export(output_path):
    price = fetch_980081_daily()
    total_return = fetch_480081_daily()
    idle_raw = fetch_511260_qfq(count=2500)
    for name, frame in [('980081', price), ('480081', total_return)]:
        if len(frame) < 400:
            raise ValueError(f'{name}数据只有{len(frame)}条，无法可靠发布')
    if price.index[-1] != total_return.index[-1]:
        raise ValueError(
            f'价格指数与全收益指数最新日期不一致：{price.index[-1].date()} / '
            f'{total_return.index[-1].date()}'
        )

    common = price.index.intersection(total_return.index)
    signal = add_indicators(price.loc[common])
    traded = _normalize_total_return(total_return.loc[common])
    idle = _align_idle(idle_raw, common)

    full_signal = signal.loc[FULL_START:]
    full_traded = traded.reindex(full_signal.index)
    full_idle = idle.reindex(full_signal.index)
    equity, fills, signals = simulate_transfer(
        full_signal, full_traded, full_idle, params=PARAMS_VALUE100_TUNED
    )

    display_signal = full_signal.loc[DISPLAY_START:]
    display_equity = equity.reindex(display_signal.index)
    display_traded = full_traded.reindex(display_signal.index)
    display_fills = fills[pd.to_datetime(fills['date']) >= pd.Timestamp(DISPLAY_START)].copy()

    periods = {
        'full': _window_result(signal, traded, idle, FULL_START),
        'train': _window_result(signal, traded, idle, TRAIN_START, TRAIN_END),
        'test': _window_result(signal, traded, idle, TEST_START, TEST_END),
        'current_methodology': _window_result(signal, traded, idle, REVISION_DATE),
    }
    if any(value is None for value in periods.values()):
        raise ValueError('至少一个展示区间没有足够历史数据')

    payload = {
        'meta': {
            'strategy': '980081专属MA250/RSI调优候选A',
            'strategy_status': '训练期调优；2023+与现行编制方法区间已做样本外验证，份额因子未启用',
            'updated_at': datetime.now(timezone(timedelta(hours=8))).isoformat(),
            'as_of_date': str(display_signal.index[-1].date()),
            'execution': '980081收盘生成信号，下一交易日开盘成交',
            'return_basis': '480081全收益指数合成单位；空仓配置511260',
            'methodology_revision_date': REVISION_DATE,
            'fee_rate': FEE_RATE,
            'min_fee': FEE_MIN,
            'params': PARAMS_VALUE100_TUNED,
            'periods': periods,
        },
        'current_status': build_current_status(
            full_signal, equity, signals, full_traded, full_idle
        ),
        'series': build_series(display_signal, display_equity, display_traded),
        'events': build_events(display_fills, display_signal),
        'trades': build_trades(display_fills),
    }
    with open(output_path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
    return payload


if __name__ == '__main__':
    site_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'site')
    os.makedirs(site_dir, exist_ok=True)
    export(os.path.join(site_dir, 'data.json'))
