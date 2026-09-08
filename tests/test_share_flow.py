import numpy as np
import pandas as pd
import pytest

import pipeline.share_flow as share_flow
from pipeline.volume_share_research import simulate_state


class _Response:
    content = b'xlsx-placeholder'

    def raise_for_status(self):
        return None


class _Session:
    def __init__(self):
        self.calls = []

    def get(self, url, params, headers, timeout):
        self.calls.append(params)
        return _Response()


def test_fetch_szse_share_history_filters_and_sorts(monkeypatch):
    fixture = pd.DataFrame({
        '日期': ['2025-07-10', '2025-07-09', '2025-07-09'],
        '基金代码': [159263, 159263, 510880],
        '基金规模(份)': ['386105126', '408105126', '100'],
    })
    monkeypatch.setattr(share_flow.pd, 'read_excel', lambda *args, **kwargs: fixture)
    session = _Session()

    result = share_flow.fetch_szse_share_history(
        start='2025-07-01', end='2025-07-31', session=session,
    )

    assert list(result.index.strftime('%Y-%m-%d')) == ['2025-07-09', '2025-07-10']
    assert result.iloc[-1]['shares'] == 386105126
    assert session.calls[0]['CATALOGID'] == 'scsj_fund_jjgm'
    assert session.calls[0]['jjlb'] == 'ETF'


def test_share_flow_indicators_use_log_changes_and_no_future_data():
    shares = pd.Series([100 * 1.01 ** i for i in range(25)])
    result = share_flow.add_share_flow_indicators(shares.to_frame('shares'), z_window=3)

    assert result['share_flow_5'].iloc[5] == pytest.approx(5 * np.log(1.01))
    assert result['share_flow_20'].iloc[20] == pytest.approx(20 * np.log(1.01))
    assert result['share_ma20'].iloc[:19].isna().all()
    assert result['flow_z20'].iloc[:22].isna().all()


def test_state_signal_executes_at_next_open():
    dates = pd.bdate_range('2026-01-05', periods=3)
    frame = pd.DataFrame({'open': [10.0, 11.0, 12.0], 'close': [10.5, 11.5, 12.5]}, index=dates)
    signal = pd.Series([True, False, False], index=dates)

    _, position, actions = simulate_state(frame, signal)

    assert position.tolist() == [False, True, False]
    assert [item['date'] for item in actions] == ['2026-01-06', '2026-01-07']
