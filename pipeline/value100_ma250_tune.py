"""针对980081的MA250参数调优与样本外验证。

参数只在训练期评分；2023年以后和现行编制方法区间只作验证，不参与选参。
"""

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from .indicators import add_indicators
from .ma250_transfer_research import (
    CACHE_DIR, PARAMS_510880, _normalize_total_return, metrics,
    simulate_transfer, trade_summary,
)


OUTPUT_PATH = Path('docs/research/value100-ma250-tuning-results.json')
RANGES = {
    'b1': [-2.5, -2.0, -1.67, -1.5, -1.0, -0.5],
    'b2': [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
    'b2r': [28.0, 32.0, 36.0, 40.0, 45.0, 50.0],
    'b3hi': [3.0, 4.0, 5.0, 6.0],
    's1': [10.0, 12.0, 14.0, 16.0],
    's2': [4.0, 5.0, 6.0, 7.0],
    's2r': [70.0, 75.0, 77.5, 80.0],
    's3pk': [4.0, 5.0, 6.0, 7.0, 8.0],
    's3dp': [1.5, 2.0, 2.33, 2.5, 3.0],
    's4pr': [3.0, 3.5, 4.0, 4.5, 5.0],
    's4r': [60.0, 65.0, 67.5, 70.0],
    'cooldown': [5, 8, 10, 12, 15],
}
TRAIN_WINDOWS = {
    'train_full': ('2014-01-01', '2022-12-31'),
    'train_early': ('2014-01-01', '2018-12-31'),
    'train_late': ('2019-01-01', '2022-12-31'),
}
VALIDATION_WINDOWS = {
    'test_2023': ('2023-01-01', None),
    'current_methodology': ('2024-10-29', None),
}

_SIGNAL = None
_TRADED = None
_IDLE = None


def _load_inputs():
    price = pd.read_pickle(CACHE_DIR / '980081.pkl')
    total = pd.read_pickle(CACHE_DIR / '480081.pkl')
    idle = pd.read_pickle(CACHE_DIR / '511260.pkl')
    common = price.index.intersection(total.index)
    signal = add_indicators(price.loc[common])
    traded = _normalize_total_return(total.loc[common])
    aligned_idle = idle.reindex(common)
    inside = (aligned_idle.index >= idle.index[0]) & (aligned_idle.index <= idle.index[-1])
    aligned_idle.loc[inside, ['open', 'close']] = (
        aligned_idle.loc[inside, ['open', 'close']].ffill()
    )
    return signal, traded, aligned_idle


def _valid_params(params):
    return params['b1'] < params['b2'] and params['s1'] > params['s2']


def _evaluate(params, start, end=None):
    signal = _SIGNAL.loc[start:end]
    traded = _TRADED.loc[start:end]
    idle = _IDLE.loc[start:end]
    equity, fills, _ = simulate_transfer(signal, traded, idle, params=params)
    result = metrics(equity['equity'])
    if result is None:
        return None
    summary = trade_summary(equity, fills)
    sells = fills[fills['action'] == 'SELL'] if len(fills) else fills
    result.update({
        'holding_pct': summary['holding_pct'],
        'closed_trades': int(len(sells)),
        'win_rate_pct': summary['win_rate_pct'],
    })
    return result


def _evaluate_windows(params, windows):
    return {
        name: _evaluate(params, start, end)
        for name, (start, end) in windows.items()
    }


def _init_worker(signal, traded, idle):
    global _SIGNAL, _TRADED, _IDLE
    _SIGNAL, _TRADED, _IDLE = signal, traded, idle


def _train_score(result):
    values = [result[name] for name in TRAIN_WINDOWS]
    if any(item is None or item['closed_trades'] < 3 for item in values):
        return -1e9
    ann = sum(item['annualized_pct'] for item in values) / len(values)
    sharpe = sum((item['sharpe'] or 0) for item in values) / len(values)
    worst_dd = min(item['max_drawdown_pct'] for item in values)
    return ann + 0.45 * sharpe - max(0.0, -worst_dd - 25.0) * 0.15


def _random_params(rng):
    params = {
        key: rng.choice(values) for key, values in RANGES.items()
    }
    params['b3lo'] = 0.0
    if params['b1'] >= params['b2']:
        params['b1'] = min(params['b1'], params['b2'] - 0.5)
    if params['s1'] <= params['s2']:
        params['s1'] = params['s2'] + 2.0
    return params


def _evaluate_candidate(params):
    train = _evaluate_windows(params, TRAIN_WINDOWS)
    return {
        'params': params,
        'train': train,
        'score': _train_score(train),
    }


def run_search(n=1000, workers=4, seed=42):
    signal, traded, idle = _load_inputs()
    global _SIGNAL, _TRADED, _IDLE
    _SIGNAL, _TRADED, _IDLE = signal, traded, idle
    rng = random.Random(seed)
    candidates = [dict(PARAMS_510880)]
    while len(candidates) < n:
        candidate = _random_params(rng)
        if _valid_params(candidate):
            candidates.append(candidate)
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(signal, traded, idle),
    ) as pool:
        rows = list(pool.map(_evaluate_candidate, candidates, chunksize=8))
    rows.sort(key=lambda row: row['score'], reverse=True)
    for row in rows[:20]:
        row['validation'] = _evaluate_windows(row['params'], VALIDATION_WINDOWS)
    baseline = next(row for row in rows if row['params'] == PARAMS_510880)
    return {
        'method': '训练期稳健评分；2023+与现行编制方法仅验证',
        'seed': seed,
        'candidate_count': n,
        'train_windows': TRAIN_WINDOWS,
        'validation_windows': VALIDATION_WINDOWS,
        'baseline': baseline,
        'top_candidates': rows[:20],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=1000)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    payload = run_search(args.n, args.workers, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    for rank, item in enumerate(payload['top_candidates'][:10], 1):
        train = item['train']['train_full']
        test = item['validation']['test_2023']
        current = item['validation']['current_methodology']
        print(
            f'{rank:2d} score={item["score"]:.2f} '
            f'train={train["annualized_pct"]:.2f}% '
            f'test={test["annualized_pct"]:.2f}% '
            f'current={current["annualized_pct"]:.2f}% '
            f'params={item["params"]}'
        )


if __name__ == '__main__':
    main()
