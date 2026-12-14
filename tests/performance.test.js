const test = require('node:test');
const assert = require('node:assert/strict');
const { readSeries, performanceSeries, alignBenchmark } = require('../assets/performance.js');

const csv = '\ufeff时间,总资产,现金,持仓市值,总收益率%,当日盈亏,仓位%,持仓数\r\n' +
  '2025-01-02 15:00:00,120,60,60,20,20,50,1\r\n' +
  '2025-01-01 15:00:00,100,50,50,0,0,50,1\r\n' +
  '2025-01-02 10:00:00,140,70,70,40,40,50,1\r\n' +
  '2025-01-03 15:00:00,90,45,45,-10,-30,50,1';
const rows = readSeries(csv);

test('乱序、同日多条及 UTF-8 BOM', () => {
  assert.deepEqual(rows.map(r=>r.value), [100,120,90]);
});
test('区间首日归零，回撤按峰值计算', () => {
  const all = performanceSeries(rows,0);
  assert.equal(all.at(-1).drawdown,-25);
  assert.equal(all.at(-1).gain.toFixed(2),'-10.00');
  assert.equal(performanceSeries(rows,2).at(-1).gain,-25);
  assert.equal(performanceSeries(rows,1)[0].drawdown,0);
  assert.equal(all[0].indexGain,null);
});
test('基准必须按日期对齐', () => {
  const prices = readSeries('日期,收盘价\n2025-01-03,150\n2025-01-01,100',true);
  assert.throws(()=>alignBenchmark(rows,prices),/2025-01-02/);
  prices.push({date:'2025-01-02',value:120});
  assert.equal(performanceSeries(rows,0,alignBenchmark(rows,prices)).at(-1).indexGain,50);
});
test('拒绝不完整、无效或非正净值', () => {
  for (const bad of ['','时间,总资产',csv.replace('01-03','02-30'),
    csv.replace(',90,',',0,'),csv.replace(',90,',',NaN,'),csv.replace(',90,',',,')])
    assert.throws(()=>readSeries(bad));
});
