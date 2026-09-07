import pandas as pd

from pipeline.ma250_transfer_research import simulate_transfer


def test_transfer_signals_at_close_and_fills_next_open():
    dates = pd.bdate_range('2026-01-01', periods=5)
    signal = pd.DataFrame({
        'open': [100, 97, 95, 114, 114],
        'close': [100, 97, 95, 114, 114],
        'ma10': [100] * 5,
        'ma250': [100] * 5,
        'ma250_slope': [0] * 5,
        'deviation': [0, -3, -5, 14, 14],
        'rsi': [50] * 5,
    }, index=dates)
    traded = pd.DataFrame({
        'open': [10, 10, 9, 12, 12],
        'close': [10, 10, 10, 12, 12],
    }, index=dates)

    equity, fills, signals = simulate_transfer(
        signal, traded, initial=10000, fee_rate=0, min_fee=0,
    )

    assert list(signals['action']) == ['BUY', 'SELL']
    assert fills.iloc[0]['signal_date'] == dates[1]
    assert fills.iloc[0]['date'] == dates[2]
    assert fills.iloc[0]['price'] == 9
    assert fills.iloc[1]['signal_date'] == dates[3]
    assert fills.iloc[1]['date'] == dates[4]
    assert fills.iloc[1]['price'] == 12
    assert equity.iloc[-1]['shares'] == 0


def test_disabled_buy_rule_is_not_reclassified():
    dates = pd.bdate_range('2026-01-01', periods=3)
    signal = pd.DataFrame({
        'open': [100, 95, 95], 'close': [100, 95, 95],
        'ma10': [100] * 3, 'ma250': [100] * 3, 'ma250_slope': [1] * 3,
        'deviation': [0, -5, -5], 'rsi': [20] * 3,
    }, index=dates)
    traded = pd.DataFrame({'open': [10] * 3, 'close': [10] * 3}, index=dates)

    _, fills, _ = simulate_transfer(
        signal, traded, initial=10000, fee_rate=0, min_fee=0,
        disabled_rules=('b1',),
    )

    assert fills.empty


def test_entry_guard_filters_b2_but_can_leave_b1_unconditional():
    dates = pd.bdate_range('2026-01-01', periods=4)
    signal = pd.DataFrame({
        'open': [100, 99, 95, 95], 'close': [100, 99, 95, 95],
        'ma10': [100] * 4, 'ma250': [100] * 4, 'ma250_slope': [1] * 4,
        'deviation': [0, -1, -5, -5], 'rsi': [50, 20, 20, 20],
        'factor_ok': [False] * 4,
    }, index=dates)
    traded = pd.DataFrame({'open': [10] * 4, 'close': [10] * 4}, index=dates)

    _, fills, _ = simulate_transfer(
        signal, traded, initial=10000, fee_rate=0, min_fee=0,
        entry_guard=lambda row, level: level == 'b1' or row['factor_ok'],
    )

    assert len(fills) == 1
    assert fills.iloc[0]['buy_level'] == 'b1'


def test_exit_guard_receives_entry_level_and_can_skip_rule():
    dates = pd.bdate_range('2026-01-01', periods=5)
    signal = pd.DataFrame({
        'open': [100, 95, 95, 106, 106], 'close': [100, 95, 95, 106, 106],
        'ma10': [100] * 5, 'ma250': [100] * 5, 'ma250_slope': [1] * 5,
        'deviation': [0, -5, -5, 6, 6], 'rsi': [50, 20, 20, 80, 80],
    }, index=dates)
    traded = pd.DataFrame({'open': [10] * 5, 'close': [10] * 5}, index=dates)
    seen = []

    _, fills, _ = simulate_transfer(
        signal, traded, initial=10000, fee_rate=0, min_fee=0,
        exit_guard=lambda row, rule, level: seen.append((rule, level)) or rule != 's2',
    )

    assert ('s2', 'b1') in seen
    assert list(fills['action']) == ['BUY']


def test_partial_exit_fires_once_and_keeps_position():
    dates = pd.bdate_range('2026-01-01', periods=5)
    signal = pd.DataFrame({
        'open': [100, 95, 95, 106, 106], 'close': [100, 95, 95, 106, 106],
        'ma10': [100] * 5, 'ma250': [100] * 5, 'ma250_slope': [1] * 5,
        'deviation': [0, -5, -5, 6, 6], 'rsi': [50, 20, 20, 80, 80],
    }, index=dates)
    traded = pd.DataFrame({'open': [10] * 5, 'close': [10] * 5}, index=dates)

    equity, fills, _ = simulate_transfer(
        signal, traded, initial=10000, fee_rate=0, min_fee=0,
        partial_exit_rules={'s2': 0.5},
    )

    sells = fills[fills['action'] == 'SELL']
    assert len(sells) == 1
    assert sells.iloc[0]['fraction'] == 0.5
    assert not bool(sells.iloc[0]['closed'])
    assert equity.iloc[-1]['shares'] == 500


def test_partial_then_full_exit_preserves_existing_bond_units():
    dates = pd.bdate_range('2026-01-01', periods=6)
    signal = pd.DataFrame({
        'open': [100, 95, 95, 106, 114, 114],
        'close': [100, 95, 95, 106, 114, 114],
        'ma10': [100] * 6, 'ma250': [100] * 6, 'ma250_slope': [1] * 6,
        'deviation': [0, -5, -5, 6, 14, 14], 'rsi': [50, 20, 20, 80, 80, 80],
    }, index=dates)
    traded = pd.DataFrame({'open': [10] * 6, 'close': [10] * 6}, index=dates)
    idle = pd.DataFrame({'open': [100] * 6, 'close': [100] * 6}, index=dates)

    equity, fills, _ = simulate_transfer(
        signal, traded, idle, initial=10000, fee_rate=0, min_fee=0,
        partial_exit_rules={'s2': 0.5},
    )

    assert list(fills['action']) == ['BUY', 'SELL', 'SELL']
    assert equity.iloc[-1]['equity'] == 10000
    assert equity.iloc[-1]['bonds'] == 100
