const COLORS = {
  text: '#c9d1d9', dim: '#8b949e', border: '#30363d', green: '#3fb950',
  red: '#f85149', blue: '#58a6ff', orange: '#d29922', purple: '#a371f7',
};

async function main() {
  try {
    const response = await fetch('./data.json', { cache: 'no-store' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    checkStaleness(data.meta.as_of_date);
    renderTopbar(data);
    renderKpis(data.meta.periods.full);
    renderStatus(data.current_status);
    renderPriceChart(data.series, data.events);
    renderIndicatorChart(data.series, data.meta.params);
    renderReturns(data.series);
    renderPeriods(data.meta.periods);
    renderTrades(data.trades);
  } catch (error) {
    showDataError(`数据加载失败：${error.message}`);
  }
}

function showDataError(message) {
  const element = document.getElementById('data-error');
  element.textContent = message;
  element.hidden = false;
}

function checkStaleness(dateText) {
  const asOf = new Date(`${dateText}T00:00:00`);
  if (Number.isNaN(asOf.getTime())) return;
  const days = Math.floor((Date.now() - asOf.getTime()) / 86400000);
  if (days > 4) showDataError(`行情已${days}天未更新（数据日期：${dateText}）。`);
}

function renderTopbar(data) {
  document.getElementById('status-dot').classList.add(data.current_status.holding ? 'holding' : 'idle');
  document.getElementById('updated-at').textContent =
    `数据日 ${data.meta.as_of_date} · 更新 ${data.meta.updated_at.slice(0, 16).replace('T', ' ')}`;
}

function signed(value, digits = 2) {
  const number = Number(value);
  return `${number > 0 ? '+' : ''}${number.toFixed(digits)}%`;
}

function tone(value) {
  return Number(value) > 0 ? 'pos' : Number(value) < 0 ? 'neg' : '';
}

function renderKpis(full) {
  const cards = [
    [signed(full.annualized_pct), '策略年化 · 2014至今', tone(full.annualized_pct)],
    [`${full.max_drawdown_pct.toFixed(2)}%`, '最大回撤', 'neg'],
    [full.sharpe.toFixed(2), '夏普比率', ''],
    [`${full.holding_pct.toFixed(1)}%`, '价值100持仓时间', ''],
    [signed(full.buy_hold_annualized_pct), '买入持有年化', tone(full.buy_hold_annualized_pct)],
    [signed(full.excess_annualized_pct), '超额年化', tone(full.excess_annualized_pct)],
  ];
  document.getElementById('kpi-row').innerHTML = cards.map(([value, label, cls]) => `
    <article class="kpi-card">
      <div class="value ${cls}">${value}</div>
      <div class="label">${label}</div>
    </article>`).join('');
}

function renderStatus(status) {
  const weight = (status.actual_weight * 100).toFixed(1);
  const bond = (status.bond_weight * 100).toFixed(1);
  const cash = (status.cash_weight * 100).toFixed(1);
  document.getElementById('status-card').innerHTML = `
    <div class="status-header">
      <div>
        <span class="eyebrow">当前执行状态</span>
        <div class="position-title">${status.position_asset}</div>
      </div>
      <div class="weight-pill">价值100 ${weight}%</div>
    </div>
    <div class="status-grid">
      <div><span class="k">日期</span><strong>${status.date}</strong></div>
      <div><span class="k">指数点位</span><strong>${status.price_raw.toFixed(2)}</strong></div>
      <div><span class="k">实际仓位</span><strong>${weight}%</strong></div>
      <div><span class="k">国债 / 现金</span><strong>${bond}% / ${cash}%</strong></div>
      <div><span class="k">MA250</span><strong>${status.ma250.toFixed(2)}</strong></div>
      <div><span class="k">MA250偏离</span><strong class="${tone(status.deviation_pct)}">${signed(status.deviation_pct)}</strong></div>
      <div><span class="k">MA250斜率(10日)</span><strong class="${tone(status.ma250_slope_pct)}">${signed(status.ma250_slope_pct)}</strong></div>
      <div><span class="k">RSI14</span><strong>${status.rsi.toFixed(1)}</strong></div>
      <div><span class="k">下一步</span><strong>${status.next_action}</strong></div>
    </div>
    <div class="signal ${status.signal_level}">${status.signal_text}</div>`;
}

const AXIS = {
  axisLine: { lineStyle: { color: COLORS.border } },
  axisLabel: { color: COLORS.dim },
  splitLine: { lineStyle: { color: '#1f252d' } },
};

function grid() {
  return { left: 58, right: 66, top: 44, bottom: 48 };
}

function yearsAgo(dateText, years) {
  const [year, month, day] = dateText.split('-').map(Number);
  return new Date(Date.UTC(year - years, month - 1, day)).toISOString().slice(0, 10);
}

function rangeStart(dates, range) {
  const last = dates.at(-1);
  if (!last || range === 'all') return 0;
  const startDate = range === 'ytd' ? `${last.slice(0, 4)}-01-01`
    : yearsAgo(last, Number.parseInt(range, 10));
  const index = dates.findIndex(date => date >= startDate);
  return index < 0 ? 0 : index;
}

function bindRanges(selector, apply) {
  const buttons = [...document.querySelectorAll(`${selector} .range-btn`)];
  buttons.forEach(button => button.addEventListener('click', () => {
    apply(button.dataset.range);
    buttons.forEach(item => item.classList.toggle('active', item === button));
  }));
  buttons.forEach(button => button.classList.toggle('active', button.dataset.range === 'all'));
  apply('all');
}

function commonTooltip() {
  return {
    trigger: 'axis', backgroundColor: '#161b22', borderColor: COLORS.border,
    textStyle: { color: COLORS.text },
  };
}

function renderPriceChart(series, events) {
  const chart = echarts.init(document.getElementById('chart-price'));
  const build = start => {
    const dates = series.dates.slice(start);
    const firstDate = dates[0] || '';
    const showEventLabels = dates.length <= 400;
    const marks = events.filter(event => event.date >= firstDate).map(event => ({
      name: event.label,
      coord: [event.date, event.index_price],
      value: event.label,
      symbol: event.action === 'BUY' ? 'pin' : 'pin',
      symbolRotate: event.action === 'BUY' ? 0 : 180,
      itemStyle: { color: event.action === 'BUY' ? COLORS.green : COLORS.red },
      label: { show: showEventLabels, color: COLORS.text, formatter: event.label },
    }));
    return {
      animation: false, backgroundColor: 'transparent', grid: grid(), tooltip: commonTooltip(),
      legend: { data: ['980081价格', 'MA250', '实际持仓%'], textStyle: { color: COLORS.dim }, top: 4 },
      xAxis: { type: 'category', data: dates, ...AXIS },
      yAxis: [
        { type: 'value', scale: true, name: '点位', ...AXIS },
        { type: 'value', min: 0, max: 100, name: '持仓%', axisLabel: { color: COLORS.dim, formatter: '{value}%' }, splitLine: { show: false } },
      ],
      dataZoom: [{ type: 'slider', height: 18, bottom: 8, borderColor: COLORS.border, fillerColor: 'rgba(88,166,255,.16)' }],
      series: [
        {
          name: '980081价格', type: 'line', data: series.close.slice(start), showSymbol: false,
          lineStyle: { width: 1.5, color: COLORS.text }, yAxisIndex: 0,
          markPoint: { symbolSize: showEventLabels ? 28 : 10, data: marks },
        },
        { name: 'MA250', type: 'line', data: series.ma250.slice(start), showSymbol: false, connectNulls: true, lineStyle: { width: 1.6, color: COLORS.orange } },
        {
          name: '实际持仓%', type: 'line', step: 'start', yAxisIndex: 1, showSymbol: false,
          data: series.actual_weight.slice(start).map(value => value === null ? null : value * 100),
          lineStyle: { width: 2, color: COLORS.green }, areaStyle: { color: 'rgba(63,185,80,.08)' },
        },
      ],
    };
  };
  bindRanges('#chart-price-ranges', range => chart.setOption(build(rangeStart(series.dates, range)), { notMerge: true }));
  window.addEventListener('resize', () => chart.resize());
}

function renderIndicatorChart(series, params) {
  const chart = echarts.init(document.getElementById('chart-indicators'));
  const build = start => ({
    animation: false, backgroundColor: 'transparent', grid: grid(), tooltip: commonTooltip(),
    legend: { data: ['MA250偏离%', 'RSI14'], textStyle: { color: COLORS.dim }, top: 4 },
    xAxis: { type: 'category', data: series.dates.slice(start), ...AXIS },
    yAxis: [
      { type: 'value', name: '偏离%', ...AXIS, axisLabel: { color: COLORS.dim, formatter: '{value}%' } },
      { type: 'value', min: 0, max: 100, name: 'RSI', axisLabel: { color: COLORS.dim }, splitLine: { show: false } },
    ],
    dataZoom: [{ type: 'slider', height: 18, bottom: 8, borderColor: COLORS.border, fillerColor: 'rgba(88,166,255,.16)' }],
    series: [
      {
        name: 'MA250偏离%', type: 'line', data: series.deviation_pct.slice(start), showSymbol: false,
        lineStyle: { color: COLORS.blue, width: 1.5 },
        markLine: { silent: true, symbol: 'none', label: { color: COLORS.dim }, data: [
          { yAxis: params.b1, name: 'b1' }, { yAxis: params.b2, name: 'b2' },
          { yAxis: params.s1, name: 's1' },
        ] },
      },
      {
        name: 'RSI14', type: 'line', yAxisIndex: 1, data: series.rsi.slice(start), showSymbol: false,
        lineStyle: { color: COLORS.purple, width: 1.3 },
        markLine: { silent: true, symbol: 'none', label: { color: COLORS.dim }, data: [
          { yAxis: params.b2r, name: '买入确认' }, { yAxis: params.s2r, name: '卖出确认' },
        ] },
      },
    ],
  });
  bindRanges('#indicator-ranges', range => chart.setOption(build(rangeStart(series.dates, range)), { notMerge: true }));
  window.addEventListener('resize', () => chart.resize());
}

function normalizedReturn(values) {
  const base = values.find(value => value !== null && value !== undefined);
  return values.map(value => value === null || value === undefined ? null : (value / base - 1) * 100);
}

function intervalStats(series, start) {
  const strategy = series.equity_strategy.slice(start);
  const benchmark = series.equity_buyhold.slice(start);
  const strategyReturn = (strategy.at(-1) / strategy[0] - 1) * 100;
  const benchmarkReturn = (benchmark.at(-1) / benchmark[0] - 1) * 100;
  let peak = strategy[0];
  let drawdown = 0;
  strategy.forEach(value => { peak = Math.max(peak, value); drawdown = Math.min(drawdown, (value / peak - 1) * 100); });
  const avgWeight = series.actual_weight.slice(start).reduce((sum, value) => sum + value, 0) / strategy.length * 100;
  return [
    ['策略区间收益', signed(strategyReturn, 1), tone(strategyReturn)],
    ['买入持有收益', signed(benchmarkReturn, 1), tone(benchmarkReturn)],
    ['区间超额收益', signed(strategyReturn - benchmarkReturn, 1), tone(strategyReturn - benchmarkReturn)],
    ['区间最大回撤', signed(drawdown, 1), 'neg'],
    ['平均实际持仓', `${avgWeight.toFixed(1)}%`, ''],
  ];
}

function renderReturns(series) {
  const chart = echarts.init(document.getElementById('chart-returns'));
  const table = document.getElementById('returns-table-body');
  const apply = range => {
    const start = rangeStart(series.dates, range);
    chart.setOption({
      animation: false, backgroundColor: 'transparent', grid: grid(), tooltip: commonTooltip(),
      legend: { data: ['MA250策略', '买入持有480081'], textStyle: { color: COLORS.dim }, top: 4 },
      xAxis: { type: 'category', data: series.dates.slice(start), ...AXIS },
      yAxis: { type: 'value', scale: true, ...AXIS, axisLabel: { color: COLORS.dim, formatter: '{value}%' } },
      dataZoom: [{ type: 'slider', height: 18, bottom: 8, borderColor: COLORS.border, fillerColor: 'rgba(88,166,255,.16)' }],
      series: [
        { name: 'MA250策略', type: 'line', data: normalizedReturn(series.equity_strategy.slice(start)), showSymbol: false, lineStyle: { color: COLORS.green, width: 2 } },
        { name: '买入持有480081', type: 'line', data: normalizedReturn(series.equity_buyhold.slice(start)), showSymbol: false, lineStyle: { color: COLORS.dim, width: 1.4, type: 'dashed' } },
      ],
    }, { notMerge: true });
    table.innerHTML = intervalStats(series, start).map(([label, value, cls]) => `<tr><td>${label}</td><td class="${cls}">${value}</td></tr>`).join('');
  };
  bindRanges('#returns-ranges', apply);
  window.addEventListener('resize', () => chart.resize());
}

function renderPeriods(periods) {
  const labels = {
    full: '全样本（2014至今）', train: '训练观察（2018—2022）',
    test: '样本外观察（2023至今）', current_methodology: '现行编制方法（2024-10-29至今）',
  };
  document.getElementById('periods-table-body').innerHTML = Object.entries(labels).map(([key, label]) => {
    const value = periods[key];
    return `<tr>
      <td>${label}</td><td>${signed(value.annualized_pct)}</td>
      <td class="neg">${value.max_drawdown_pct.toFixed(2)}%</td><td>${value.sharpe.toFixed(2)}</td>
      <td>${value.holding_pct.toFixed(1)}%</td><td>${value.closed_trades}</td>
      <td>${signed(value.buy_hold_annualized_pct)}</td>
      <td class="${tone(value.excess_annualized_pct)}">${signed(value.excess_annualized_pct)}</td>
    </tr>`;
  }).join('');
}

function renderTrades(trades) {
  const rows = trades.slice(-24).reverse();
  document.getElementById('trades-table-body').innerHTML = rows.length ? rows.map(trade => `
    <tr>
      <td>${trade.signal_date}</td><td>${trade.date}</td>
      <td class="${trade.action === 'BUY' ? 'pos' : 'neg'}">${trade.action === 'BUY' ? '买入' : '卖出'}</td>
      <td class="reason-cell">${trade.rule}</td><td>${trade.price.toFixed(3)}</td>
      <td class="${trade.pnl_pct === null ? '' : tone(trade.pnl_pct)}">${trade.pnl_pct === null ? '—' : signed(trade.pnl_pct)}</td>
      <td>${trade.hold_days === null ? '—' : `${trade.hold_days}天`}</td>
    </tr>`).join('') : '<tr><td colspan="7">暂无成交记录</td></tr>';
}

document.addEventListener('DOMContentLoaded', main);
