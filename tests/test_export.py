import json

import numpy as np
import pandas as pd
import pytest

import pipeline.export as export_mod


def _build_fixture():
    n = 1900
    dates = pd.bdate_range('2013-01-01', periods=n)
    t = np.arange(n)
    price = 1000 + t * 0.28 + 145 * np.sin(t / 75)
    total = price * (1 + t * 0.00008)

    def frame(values):
        return pd.DataFrame({
            'open': values * 0.999,
            'close': values,
            'high': values * 1.004,
            'low': values * 0.996,
            'volume': np.full(n, 1_000_000.0),
            'close_raw': values,
            'high_raw': values * 1.004,
            'low_raw': values * 0.996,
            'adjust_factor': np.ones(n),
        }, index=dates)

    idle_values = np.full(n, 100.0)
    return frame(price), frame(total), frame(idle_values)


def test_export_end_to_end(tmp_path, monkeypatch):
    price, total_return, idle = _build_fixture()
    monkeypatch.setattr(export_mod, 'fetch_980081_daily', lambda: price)
    monkeypatch.setattr(export_mod, 'fetch_480081_daily', lambda: total_return)
    monkeypatch.setattr(export_mod, 'fetch_511260_qfq', lambda count=2500: idle)
    monkeypatch.setattr(export_mod, 'DISPLAY_START', '2015-01-01')
    monkeypatch.setattr(export_mod, 'FULL_START', '2014-01-01')
    monkeypatch.setattr(export_mod, 'TRAIN_START', '2015-01-01')
    monkeypatch.setattr(export_mod, 'TRAIN_END', '2017-12-31')
    monkeypatch.setattr(export_mod, 'TEST_START', '2018-01-01')
    monkeypatch.setattr(export_mod, 'TEST_END', '2019-12-31')
    monkeypatch.setattr(export_mod, 'REVISION_DATE', '2019-01-01')

    out_path = tmp_path / 'data.json'
    payload = export_mod.export(str(out_path))

    assert json.loads(out_path.read_text(encoding='utf-8')) == payload
    assert payload['meta']['strategy'] == '980081专属MA250/RSI调优候选A'
    assert payload['meta']['params']['b3hi'] == 6.0
    assert set(payload['meta']['periods']) == {
        'full', 'train', 'test', 'current_methodology',
    }
    assert payload['current_status']['date'] == str(price.index[-1].date())
    assert 0 <= payload['current_status']['actual_weight'] <= 1
    assert payload['current_status']['next_action']
    for key in (
        'dates', 'close', 'ma250', 'deviation_pct', 'rsi', 'actual_weight',
        'equity_strategy', 'equity_buyhold',
    ):
        assert key in payload['series']
        assert len(payload['series'][key]) == len(payload['series']['dates'])
    assert payload['events']
    assert payload['trades']
    assert 'NaN' not in out_path.read_text(encoding='utf-8')


def test_export_rejects_mismatched_latest_index_dates(tmp_path, monkeypatch):
    price, total_return, idle = _build_fixture()
    monkeypatch.setattr(export_mod, 'fetch_980081_daily', lambda: price)
    monkeypatch.setattr(export_mod, 'fetch_480081_daily', lambda: total_return.iloc[:-1])
    monkeypatch.setattr(export_mod, 'fetch_511260_qfq', lambda count=2500: idle)

    with pytest.raises(ValueError, match='最新日期不一致'):
        export_mod.export(str(tmp_path / 'data.json'))
