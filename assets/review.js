const $ = selector => document.querySelector(selector);
const chart = echarts.init($('#chart'));
const pct = n => n.toFixed(2) + '%';
const money = n => n.toLocaleString('zh-CN',{minimumFractionDigits:2,maximumFractionDigits:2});
let rows, benchmark, current, period = 0, example, importingIndex;

function demo() {
  rows = [];
  benchmark = new Map();
  example = true;
  let seed = 48, value = 1000000, index = 3000;
  const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  for (let d = new Date('2025-01-01'); rows.length < 120; d.setUTCDate(d.getUTCDate()+1)) {
    if ([0,6].includes(d.getUTCDay())) continue;
    const date = d.toISOString().slice(0,10);
    const shock = (random()-.45)*.027;
    value *= 1 + shock + .002*Math.sin(rows.length/8);
    index *= 1 + shock*.63 + (random()-.55)*.013;
    rows.push({date,value,exposure:65+random()*20,count:22});
    benchmark.set(date,index);
  }
  reset();
}
function reset() {
  period = 0;
  $('#err').textContent = '';
  render();
}
function render() {
  current = performanceSeries(rows, period, benchmark);
  const last = current.at(-1);
  const trough = current.reduce((a,b) => a.drawdown < b.drawdown ? a : b);
  $('#status').textContent = example ? '合成示例 · 非实际业绩' : '本地净值';
  $('#dates').textContent = current[0].date + ' — ' + last.date;
  $('#bench').disabled = example;
  $('#bench').title = example ? '请先导入净值' : '导入基准收盘价';
  $('#ranges').querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', +b.value === period));
  $('#cards').innerHTML = [
    ['期末资产（元）',money(last.value),'仓位 ' + pct(last.exposure)],
    ['区间收益',pct(last.gain),current.length + ' 个记录日'],
    ['最大回撤',pct(trough.drawdown),trough.drawdown ? '低点 ' + trough.date : '区间内无回撤'],
    ['超额收益',benchmark ? (last.gain-last.indexGain).toFixed(2)+' 个百分点' : '—',
     benchmark ? '基准收益 ' + pct(last.indexGain) : '可导入基准 CSV']
  ].map(([name,n,desc],i) => '<section><small>'+name+'</small><b style="color:'+['#142b46','#245dda','#c45441','#087f79'][i]+'">'+n+'</b><small>'+desc+'</small></section>').join('');
  const series = (name,key,color,axis) => ({
    type:'line',name,xAxisIndex:axis,yAxisIndex:axis,showSymbol:false,
    lineStyle:{width:2,color},color,areaStyle:key==='indexGain'?undefined:{opacity:.1},
    data:current.map(r=>r[key])
  });
  const lines = [series('组合收益','gain','#2863e1',0)];
  if (benchmark) lines.push(series('基准收益','indexGain','#099e91',0));
  lines.push(series('回撤','drawdown','#dc715a',1));
  chart.setOption({
    animation:false, legend:{top:12,left:0,icon:'roundRect',itemHeight:4,itemWidth:16,selectedMode:false},
    tooltip:{trigger:'axis',confine:true,valueFormatter:pct},
    axisPointer:{link:[{xAxisIndex:'all'}]},
    grid:[{top:56,bottom:145},{height:77,bottom:38}].map(g=>({...g,left:58,right:22})),
    xAxis:[0,1].map(gridIndex=>({gridIndex,type:'category',boundaryGap:false,
      data:current.map(r=>r.date),axisLabel:{show:!!gridIndex,formatter:s=>s.slice(5),hideOverlap:true},
      axisLine:{show:false},axisTick:{show:false}})),
    yAxis:[0,1].map(gridIndex=>({gridIndex,type:'value',splitNumber:gridIndex?2:4,
      max:gridIndex?0:undefined,min:gridIndex && !trough.drawdown?-1:undefined,
      axisLabel:{formatter:'{value}%'},splitLine:{lineStyle:{color:'#e9eef4'}}})),series:lines
  },true);
  $('#note').textContent = '当前回撤 ' + pct(last.drawdown) + '　·　区间首日归零，按每日最后一条记录计算';
  $('tbody').innerHTML = current.slice(-5).reverse().map(r=>'<tr>'+[
    r.date,money(r.value),pct(r.gain),pct(r.drawdown),pct(r.exposure),r.count
  ].map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('');
}
$('#ranges').onclick = e => {
  if (e.target.tagName === 'BUTTON') { period = +e.target.value; render(); }
};
$('#demo').onclick = demo;
for (const id of ['#open','#bench']) $(id).onclick = () => {
  importingIndex = id === '#bench';
  $('#file').click();
};
$('#file').onchange = async e => {
  const file = e.target.files[0], isIndex = importingIndex;
  if (!file) return;
  e.target.value = '';
  try {
    const parsed = readSeries(await file.text(), isIndex);
    if (isIndex) benchmark = alignBenchmark(rows,parsed);
    else { rows = parsed; benchmark = null; example = false; }
    reset();
  } catch (err) {
    $('#err').textContent = '导入失败，保留原数据。' + err.message;
  }
};
$('#export').onclick = () => {
  const csv = ['日期,总资产,区间收益%,回撤%,仓位%,持仓数,基准收益%,超额百分点',
    ...current.map(r=>[r.date,r.value.toFixed(2),r.gain.toFixed(4),r.drawdown.toFixed(4),
      r.exposure,r.count,r.indexGain?.toFixed(4) ?? '',benchmark?(r.gain-r.indexGain).toFixed(4):''].join(','))];
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob(['\ufeff'+csv.join('\r\n')],{type:'text/csv'}));
  a.download = (example?'合成示例':'组合复盘')+'-'+current.at(-1).date+'.csv';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
};
window.addEventListener('resize',()=>chart.resize());
demo();
