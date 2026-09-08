"""深交所ETF日度份额与份额流指标。"""

import io
import random
import warnings

import numpy as np
import pandas as pd
import requests


SZSE_SCALE_URL = 'https://www.szse.cn/api/report/ShowReport'
SZSE_SCALE_REFERER = 'https://www.szse.cn/market/fund/volume/etf/index.html'


def _date_chunks(start, end, months=5):
    current = pd.Timestamp(start).normalize()
    final = pd.Timestamp(end).normalize()
    if current > final:
        raise ValueError('start不能晚于end')
    while current <= final:
        chunk_end = min(current + pd.DateOffset(months=months) - pd.Timedelta(days=1), final)
        yield current, chunk_end
        current = chunk_end + pd.Timedelta(days=1)


def fetch_szse_share_history(fund_code='159263', start='2025-01-01', end=None,
                             timeout=30, session=requests):
    """从深交所基金规模日频接口取得单只ETF的精确基金份额。"""
    end = pd.Timestamp(end or pd.Timestamp.now(tz='Asia/Shanghai').date())
    parts = []
    headers = {
        'Referer': SZSE_SCALE_REFERER,
        'User-Agent': (
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
            'AppleWebKit/537.36 Chrome/132.0.0.0 Safari/537.36'
        ),
    }
    for chunk_start, chunk_end in _date_chunks(start, end):
        params = {
            'SHOWTYPE': 'xlsx', 'CATALOGID': 'scsj_fund_jjgm', 'TABKEY': 'tab1',
            'txtStart': chunk_start.strftime('%Y-%m-%d'),
            'txtEnd': chunk_end.strftime('%Y-%m-%d'),
            'jjlb': 'ETF', 'random': str(random.random()),
        }
        response = session.get(
            SZSE_SCALE_URL, params=params, headers=headers, timeout=timeout,
        )
        response.raise_for_status()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            frame = pd.read_excel(io.BytesIO(response.content), engine='openpyxl')
        required = {'日期', '基金代码', '基金规模(份)'}
        if not required.issubset(frame.columns):
            raise ValueError(f'深交所份额响应缺少字段: {sorted(required - set(frame.columns))}')
        codes = pd.to_numeric(frame['基金代码'], errors='coerce')
        selected = frame.loc[codes.eq(int(fund_code)), ['日期', '基金规模(份)']].copy()
        selected['date'] = pd.to_datetime(selected['日期'], errors='coerce')
        selected['shares'] = pd.to_numeric(selected['基金规模(份)'], errors='coerce')
        parts.append(selected[['date', 'shares']].dropna())
    if not parts:
        return pd.DataFrame(columns=['shares'], index=pd.DatetimeIndex([], name='date'))
    result = pd.concat(parts).drop_duplicates('date', keep='last').set_index('date').sort_index()
    result = result[result['shares'] > 0]
    if result.empty:
        raise ValueError(f'深交所未返回ETF {fund_code} 的份额数据')
    result.index.name = 'date'
    return result


def add_share_flow_indicators(frame, share_col='shares', z_window=252):
    """添加510880同口径的5/20日份额流和20日份额流Z分数。"""
    if share_col not in frame:
        raise KeyError(f'missing share column: {share_col}')
    if z_window < 2:
        raise ValueError('z_window至少为2')
    out = frame.copy()
    shares = pd.to_numeric(out[share_col], errors='coerce').where(lambda x: x > 0)
    log_shares = np.log(shares)
    out['share_flow_5'] = log_shares.diff(5)
    out['share_flow_20'] = log_shares.diff(20)
    out['share_ma5'] = shares.rolling(5).mean()
    out['share_ma20'] = shares.rolling(20).mean()
    mean = out['share_flow_20'].rolling(z_window).mean()
    std = out['share_flow_20'].rolling(z_window).std(ddof=0)
    out['flow_z20'] = (out['share_flow_20'] - mean) / std.mask(std.abs() < 1e-12)
    return out
