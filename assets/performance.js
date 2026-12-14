// V1 csv.writer emits numeric columns and ISO timestamps without embedded commas.
function readSeries(text, benchmark = false) {
  const [header, ...lines] = text.trim().split(/\r?\n/);
  const columns = header.split(',');
  const keys = benchmark ? ['日期', '收盘价'] : ['时间', '总资产', '仓位%', '持仓数'];
  const indices = keys.map(k => columns.indexOf(k));
  if (indices.includes(-1)) throw Error('缺少必需列，请检查 ' + keys.join('、'));
  const days = new Map();
  lines.forEach((line, i) => {
    if (!line.trim()) return;
    const cells = line.split(',');
    const [time, ...values] = indices.map(j => cells[j]?.trim() || '');
    const [value, exposure, count] = values.map(Number);
    const format = benchmark ? /^\d{4}-\d\d-\d\d$/ : /^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d$/;
    const stamp = Date.parse(time.replace(' ', 'T') + (benchmark ? 'T00:00:00Z' : 'Z'));
    if (!format.test(time) || !Number.isFinite(stamp) ||
        new Date(stamp).toISOString().replace('T',' ').slice(0,time.length) !== time ||
        values.some(v => !v || !Number.isFinite(Number(v))) || value <= 0 ||
        (!benchmark && (exposure < 0 || !Number.isSafeInteger(count) || count < 0))) {
      throw Error('第 ' + (i+2) + ' 行日期或数值无效');
    }
    const date = time.slice(0,10);
    if (!days.has(date) || time >= days.get(date).time)
      days.set(date, {time, date, value, exposure, count});
  });
  if (days.size < 2) throw Error('至少需要两个不同日期的记录');
  return [...days.values()].sort((a,b) => a.time.localeCompare(b.time));
}

function performanceSeries(rows, period, benchmark) {
  const selected = rows.slice(-period);
  let peak = selected[0].value;
  return selected.map(row => {
    peak = Math.max(peak, row.value);
    return {...row, gain: (row.value / selected[0].value - 1)*100,
      drawdown: (row.value / peak - 1)*100,
      indexGain: benchmark ? (benchmark.get(row.date)/benchmark.get(selected[0].date)-1)*100 : null};
  });
}

function alignBenchmark(rows, prices) {
  const map = new Map(prices.map(p => [p.date, p.value]));
  const missing = rows.find(r => !map.has(r.date));
  if (missing) throw Error('基准缺少 ' + missing.date + '，请覆盖全部净值日期');
  return map;
}

if (typeof module !== 'undefined') module.exports = {readSeries, performanceSeries, alignBenchmark};
