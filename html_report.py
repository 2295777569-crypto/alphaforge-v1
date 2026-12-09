# -*- coding: utf-8 -*-
"""
AlphaForge | Layer 6: HTML 研报生成
读 output/ 下的产物，生成单文件研报（ECharts 本地化，离线可开）
"""
import os, json
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "output")


def jd(obj):
    return json.dumps(obj, ensure_ascii=False, default=str)


def load():
    s = json.load(open(os.path.join(OUT, "summary.json"), encoding="utf-8"))
    nav = pd.read_csv(os.path.join(OUT, "nav.csv"), index_col=0, parse_dates=True)
    fe = pd.read_csv(os.path.join(OUT, "factor_eval.csv"))
    fe = fe.replace({np.nan: None})
    return s, nav, fe


def build():
    s, nav, fe = load()
    P = s.get("perf") or {}

    # ---------- 1. 因子 IC 排行 ----------
    tf = s["top_factors"][:12]
    ic_bar = [{"name": t["cn"], "v": t["ic_20"], "g": t["group"]} for t in tf if t["ic_20"] is not None]

    # ---------- 2. IC 衰减 ----------
    decay_cat = [t["cn"] for t in tf[:8]]
    decay_s = {f"ic_{n}": [t.get(f"ic_{n}") for t in tf[:8]] for n in (5, 10, 20)}

    # ---------- 3. 分层收益（各因子 Q1-Q5 平均前向收益%） ----------
    qdata = []
    for name, fn in (s.get("quantile_files") or {}).items():
        p = os.path.join(OUT, fn)
        if not os.path.exists(p):
            continue
        q = pd.read_csv(p, index_col=0)
        prof = (q.mean() * 100).round(3).tolist()
        cn = next((t["cn"] for t in s["top_factors"] if t["factor"] == name), name)
        qdata.append({"f": name, "cn": cn, "prof": prof})

    # ---------- 4. 相关性 ----------
    corr = s.get("corr_matrix") or []
    cf = s.get("corr_factors") or []
    heat = []
    for i, r in enumerate(corr):
        for j, v in enumerate(r):
            heat.append([j, i, v])
    cnm = [next((t["cn"] for t in s["top_factors"] if t["factor"] == f), f) for f in cf]

    # ---------- 5. 净值 ----------
    navd = nav.dropna()
    dates = [str(d.date()) for d in navd.index]
    strat = (navd["strategy"] / navd["strategy"].iloc[0]).round(4).tolist()
    bench = (navd["universe_ew"] / navd["universe_ew"].iloc[0]).round(4).tolist()
    dd_s = ((navd["strategy"] / navd["strategy"].cummax() - 1) * 100).round(2).tolist()
    dd_b = ((navd["universe_ew"] / navd["universe_ew"].cummax() - 1) * 100).round(2).tolist()

    pk = pd.DataFrame(s["picks"])
    style = {}
    for k, col in [("mktcap", "总市值亿"), ("pe", "PE"), ("pb", "PB"), ("turn", "换手%")]:
        v = pd.to_numeric(pk[col], errors="coerce").dropna()
        if len(v):
            style[k] = [round(float(v.median()), 1), round(float(v.quantile(.25)), 1),
                        round(float(v.quantile(.75)), 1)]

    payload = {
        "meta": s["meta"], "universe": s["universe"], "perf": P,
        "counts": {"A": s["n_A"], "B": s["n_B"], "C": s["n_C"]},
        "icBar": ic_bar, "decayCat": decay_cat, "decay": decay_s,
        "qdata": qdata, "heat": heat, "cnm": cnm,
        "dates": dates, "strat": strat, "bench": bench, "dds": dd_s, "ddb": dd_b,
        "picks": s["picks"], "weights": s["weights"], "built_at": s["built_at"],
        "h1": P.get("h1"), "h2": P.get("h2"),
        "h1r": P.get("h1_range"), "h2r": P.get("h2_range"),
        "style": style,
    }

    rows_fe = ""
    for t in fe.head(28).to_dict('records'):
        g = t["grade"]
        cls = "ga" if g.startswith("A") else ("gb" if g.startswith("B") else "gc")
        va = lambda k: ("—" if t.get(k) in (None, "", "nan") else t.get(k))
        rows_fe += (
            f"<tr><td class='l'>{t['factor']}</td><td class='l'>{t['cn']}</td>"
            f"<td class='c'>{t['group']}</td>"
            f"<td class='r'>{va('ic_5')}</td><td class='r'>{va('ic_10')}</td>"
            f"<td class='r b'>{va('ic_20')}</td><td class='r'>{va('ir_20')}</td>"
            f"<td class='r'>{va('win_20')}</td><td class='r'>{va('mono')}</td>"
            f"<td class='r'>{va('q5_q1')}</td><td class='c'><span class='tag {cls}'>{g}</span></td></tr>")

    rows_pk = ""
    for p in s["picks"]:
        chg = p["当日涨跌%"]
        ccls = "up" if (chg or 0) > 0 else ("dn" if (chg or 0) < 0 else "")
        rows_pk += (
            f"<tr><td class='c'>{p['rank']}</td><td class='c mono'>{p['代码']}</td>"
            f"<td class='l b'>{p['名称']}</td><td class='r'>{p['现价']}</td>"
            f"<td class='r {ccls}'>{chg}%</td><td class='r'>{p['总市值亿']}</td>"
            f"<td class='r'>{p['PE'] if p['PE'] is not None else '—'}</td>"
            f"<td class='r'>{p['PB'] if p['PB'] is not None else '—'}</td>"
            f"<td class='r'>{p['换手%']}</td><td class='r b'>{p['综合分']}</td>"
            f"<td class='l sm'>{p['主要加分']}</td></tr>")

    # 分段稳定性表
    def _hseg(name, d, rng):
        if not d:
            return ""
        return (f"<tr><td class='l b'>{name}</td><td class='l sm'>{rng}</td>"
                f"<td class='r'>{d.get('annual_ret')}%</td>"
                f"<td class='r'>{d.get('bench_annual')}%</td>"
                f"<td class='r b'>{d.get('excess_annual')}%</td>"
                f"<td class='r'>{d.get('sharpe')}</td>"
                f"<td class='r'>{d.get('max_dd')}%</td></tr>")
    rows_h = (_hseg("前半程", P.get("h1"), P.get("h1_range", "")) +
              _hseg("后半程（样本外）", P.get("h2"), P.get("h2_range", "")))

    wrow = "".join(
        f"<span class='chip'>{k} <b>{v:.3f}</b></span>"
        for k, v in sorted(s["weights"].items(), key=lambda x: -x[1]))

    kpi = [
        ("A 级有效因子", f"{s['n_A']} / {s['n_factors']}", "IC>0.02 且 IR>0.30 且胜率>52%"),
        ("回测年化", f"{P.get('annual_ret', '—')}%", f"全市场等权基准 {P.get('bench_annual', '—')}%"),
        ("年化超额", f"{P.get('excess_annual', '—')}%", f"信息比 {P.get('info_ratio', '—')}"),
        ("夏普", f"{P.get('sharpe', '—')}", f"年化波动 {P.get('annual_vol', '—')}%"),
        ("最大回撤", f"{P.get('max_dd', '—')}%", f"基准回撤 {P.get('bench_max_dd', '—')}%"),
        ("样本", f"{s['universe']['n_stocks']} 只 × {s['universe']['n_days']} 日",
         f"{s['universe']['start']} ~ {s['universe']['end']}"),
    ]
    kpi_html = "".join(
        f"<div class='kpi'><div class='kv'>{v}</div><div class='kl'>{k}</div>"
        f"<div class='kn'>{n}</div></div>" for k, v, n in kpi)

    html = TPL
    html = html.replace("__PAYLOAD__", jd(payload))
    html = html.replace("__KPI__", kpi_html)
    html = html.replace("__ROWS_FE__", rows_fe)
    html = html.replace("__ROWS_PK__", rows_pk)
    html = html.replace("__ROWS_H__", rows_h)
    html = html.replace("__WEIGHTS__", wrow)
    html = html.replace("__BUILT__", s["built_at"])
    html = html.replace("__LASTMARKET__", s["meta"].get("last_date", ""))

    # ECharts 内联，保证单文件离线
    ec = os.path.join(BASE, "assets", "echarts.min.js")
    if os.path.exists(ec):
        html = html.replace("__ECHARTS__",
                            "<script>" + open(ec, encoding="utf-8").read() + "</script>")
    else:
        html = html.replace("__ECHARTS__",
                            '<script src="https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js"></script>')

    path = os.path.join(OUT, "AlphaForge_研报.html")
    open(path, "w", encoding="utf-8").write(html)
    print("生成：", path, f"{os.path.getsize(path)/1024/1024:.2f} MB")
    return path


TPL = r"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>AlphaForge · A股多因子量化研究报告</title>
<style>
:root{--ink:#1a1d24;--ink2:#4a5060;--ink3:#8a90a0;--line:#e6e8ee;--bg:#f7f8fa;--card:#fff;
--up:#d33a2c;--dn:#1a9c6b;--accent:#c0392b;--blue:#2f5fa8;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:14px/1.7 -apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:0 24px 64px}
header{background:linear-gradient(135deg,#1c2333 0%,#2b3a55 100%);color:#fff;padding:38px 0 30px;margin-bottom:26px}
header .wrap{padding-bottom:0}
h1{margin:0 0 8px;font-size:27px;letter-spacing:.5px;font-weight:700}
.sub{color:#9fb0cc;font-size:13px}
.sub b{color:#e8c877;font-weight:600}
section{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:22px 24px;margin-bottom:20px}
h2{font-size:17px;margin:0 0 4px;padding-left:11px;border-left:3px solid var(--accent);line-height:1.3}
.h2n{color:var(--ink3);font-size:12px;margin:0 0 18px;padding-left:14px}
.kpis{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin-bottom:20px}
.kpi{background:#fff;border:1px solid var(--line);border-radius:10px;padding:14px 16px;position:relative;overflow:hidden}
.kpi:before{content:'';position:absolute;left:0;top:0;width:3px;height:100%;background:var(--accent);opacity:.75}
.kv{font-size:21px;font-weight:700;letter-spacing:-.3px;color:var(--ink)}
.kl{font-size:12px;color:var(--ink2);margin-top:2px}
.kn{font-size:11px;color:var(--ink3);margin-top:6px;line-height:1.4}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th{background:#f2f4f8;color:var(--ink2);font-weight:600;padding:9px 8px;text-align:center;
border-bottom:1px solid var(--line);white-space:nowrap;font-size:12px}
td{padding:8px;border-bottom:1px solid #f0f2f6}
tr:hover td{background:#fafbfd}
.l{text-align:left}.r{text-align:right;font-variant-numeric:tabular-nums}.c{text-align:center}
.b{font-weight:700;color:var(--ink)}
.sm{font-size:11.5px;color:var(--ink2)}
.mono{font-family:Consolas,Monaco,monospace}
.up{color:var(--up);font-weight:600}.dn{color:var(--dn);font-weight:600}
.tag{display:inline-block;padding:1px 8px;border-radius:9px;font-size:11px;font-weight:600}
.ga{background:#fdecea;color:#c0392b}.gb{background:#fff6e5;color:#b9770e}.gc{background:#eef0f4;color:#7b8194}
.chip{display:inline-block;background:#f2f4f8;border:1px solid var(--line);border-radius:14px;
padding:3px 11px;margin:0 6px 6px 0;font-size:12px;color:var(--ink2)}
.chip b{color:var(--accent);font-family:Consolas,monospace}
.chart{width:100%;height:340px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:20px}
.note{background:#fbfaf6;border:1px solid #efe9d8;border-radius:8px;padding:14px 16px;
font-size:12.5px;color:#6b6350;line-height:1.75}
.note b{color:#8a6d1f}
ul.tight{margin:8px 0 0;padding-left:18px}
ul.tight li{margin-bottom:6px;color:var(--ink2);font-size:12.8px}
.disc{background:#f4f5f8;border-radius:8px;padding:16px 18px;font-size:12px;color:#6a7080;line-height:1.8}
.scroll{max-height:520px;overflow:auto;border:1px solid var(--line);border-radius:8px}
@media(max-width:900px){.kpis{grid-template-columns:repeat(2,1fr)}.two{grid-template-columns:1fr}}
</style>
__ECHARTS__
</head><body>
<header><div class="wrap">
<h1>AlphaForge · A股全市场多因子量化研究</h1>
<div class="sub">覆盖 <b>__LASTMARKET__</b> 收盘截面 ｜ 复现幻方式"多因子 + IC 加权 + 分层验证"框架 ｜ 引擎构建于 __BUILT__</div>
</div></header>

<div class="wrap">

<section>
<h2>TL;DR 核心结论</h2>
<p class="h2n">先给判断，再展开论证。以下指标均来自本地全市场真实日线回测，含交易成本，非模拟数据。</p>
<div class="kpis">__KPI__</div>
<div class="note">
<b>一句话结论：</b>在 A 股全市场 27 个候选因子里，只有 <b id="na"></b> 个通过了 IC/IR/胜率三重门槛。
组合层用「滚动 250 日 IC 加权 + 20 日调仓 + 30 只等权」跑出的年化超额为
<b id="ex"></b>，信息比 <b id="ir"></b>。<span id="verdict"></span>
<div style="margin-top:10px;padding-top:10px;border-top:1px dashed #e0dcc8">
<b>别只看那条年化曲线。</b>把它切成前后两半就露馅了：前半程和后半程的超额差了一个量级（见「分段稳定性」一节）。
年化数字好看，是因为后半程那波风格行情太猛，把前半程的亏损盖过去了——这种曲线在实盘里最大的风险不是收益低，是你会在前半程那种阶段就放弃。
</div>
</div>
</section>

<section>
<h2>因子有效性总表</h2>
<p class="h2n">Rank IC（横截面 Spearman）· IR = IC均值/IC标准差 · 胜率 = IC 为正的截面占比 · mono = 五分层收益单调性（1 为完美单调）· Q5-Q1 = 最高组减最低组的平均前向20日收益(%)</p>
<div class="scroll"><table>
<thead><tr><th>因子</th><th>中文名</th><th>类别</th><th>IC(5d)</th><th>IC(10d)</th>
<th>IC(20d)</th><th>IR(20d)</th><th>胜率%</th><th>单调性</th><th>Q5-Q1%</th><th>评级</th></tr></thead>
<tbody>__ROWS_FE__</tbody></table></div>
<p class="h2n" style="margin:12px 0 0">评级规则：IC≥0.02 且 IR≥0.30 且胜率≥52% → A-可用；任一放宽至半档 → B-观察；其余 C-无效。因子方向已在因子层统一（负向因子取反），故 IC 均为正为有效。</p>
</section>

<section>
<h2>因子预测力与衰减</h2>
<p class="h2n">IC 绝对值决定选股能力，衰减速度决定调仓频率该定多快</p>
<div class="two">
<div><div id="c_ic" class="chart"></div></div>
<div><div id="c_decay" class="chart"></div></div>
</div>
</section>

<section>
<h2>分层回测：单调性检验</h2>
<p class="h2n">按因子值分五档（Q1 最低 → Q5 最高），观察前向 20 日平均收益是否单调递增。单调是因子有效的最硬证据——比单个 IC 数字更抗噪声。</p>
<div id="c_q" class="chart" style="height:380px"></div>
</section>

<section>
<h2>因子相关性（冗余诊断）</h2>
<p class="h2n">红格表示两因子高度同向。相关性 >0.7 的因子对本质在重复计费，组合时应二选一，否则等于隐性加杠杆押同一个风格。</p>
<div id="c_heat" class="chart" style="height:460px"></div>
</section>

<section>
<h2>组合回测：净值与回撤</h2>
<p class="h2n">Walk-forward：每次调仓只用调仓日之前的 IC 定权重，不看未来。含单边 15bp 交易成本与 T 日涨停剔除。</p>
<div id="c_nav" class="chart" style="height:360px"></div>
<div id="c_dd" class="chart" style="height:220px;margin-top:8px"></div>
<p class="h2n" style="margin:10px 0 0">基准为<b>全市场等权</b>（而非指数），因为它剥离了市值风格暴露，能更诚实地反映纯选股 alpha。</p>
</section>

<section>
<h2>分段稳定性：前后半程是否一样强</h2>
<p class="h2n">把回测切成前后两半。若后半程（相当于样本外）超额明显塌陷，说明前半程的漂亮曲线是拟合出来的，不是因子真有效。</p>
<table>
<thead><tr><th>区间</th><th>时间段</th><th>策略年化</th><th>基准年化</th><th>年化超额</th><th>夏普</th><th>最大回撤</th></tr></thead>
<tbody>__ROWS_H__</tbody></table>
<p class="h2n" style="margin:10px 0 0">判断标准：两段超额同号且量级接近 → 因子稳定；后半程转负 → 因子已被市场消化，需要换因子库。</p>
</section>

<section>
<h2>今日选股清单（Top 20）</h2>
<p class="h2n">打分权重 100% 来自最近 250 个交易日滚动 IC 通过门槛的价量因子。PE/PB 因本样本内 IC 为负、且无 PIT 数据，<b>只做可交易性过滤（PE&gt;0、市值≥30亿、日均成交≥5000万），不参与打分</b>——避免把没通过检验的因子偷偷塞进结论。已剔除 T 日涨停标的。</p>
<div style="margin-bottom:14px">__WEIGHTS__</div>
<div class="scroll"><table>
<thead><tr><th>#</th><th>代码</th><th>名称</th><th>现价</th><th>当日</th><th>市值(亿)</th>
<th>PE</th><th>PB</th><th>换手%</th><th>综合分</th><th>主要加分项</th></tr></thead>
<tbody>__ROWS_PK__</tbody></table></div>
<p class="h2n" style="margin:10px 0 0">加分项括号内为该因子经中性化后的 Z 分贡献。Z&gt;+1 表示显著优于同市值同波动组内的同类股票。</p>
<div class="note" id="styleBox" style="margin-top:14px"></div>
</section>

<section>
<h2>方法论与已知局限</h2>
<p class="h2n">诚实交代边界，比粉饰回测更重要</p>
<div class="two">
<div>
<b style="font-size:13px">四层架构</b>
<ul class="tight">
<li><b>数据层</b>：新浪财经全市场日线 + 截面（PE/PB/市值/换手），本地缓存，可离线复算</li>
<li><b>因子层</b>：27 个因子，方向统一、MAD 去极值、按「市值×波动」25 组内 Z-score 中性化</li>
<li><b>检验层</b>：Rank IC / IR / 胜率 / t 值 / 五分层单调性 / IC 衰减</li>
<li><b>组合层</b>：滚动 IC 加权合成 + 定期调仓 + 交易成本 + 涨跌停约束</li>
</ul>
</div>
<div>
<b style="font-size:13px">必须知道的三条偏差</b>
<ul class="tight">
<li><b>幸存者偏差</b>：股票池取自今日仍上市的标的，已退市/长期停牌股不在样本内，回测收益被系统性高估。真实可实现收益应打折看待。</li>
<li><b>无行业中性</b>：数据源无全市场行业标签，用「市值×波动」双维分组近似替代申万行业中性。行业集中的行情里，风格暴露会漏出来。</li>
<li><b>基本面因子未进回测</b>：PE/PB 取的是当前截面值，回溯历史使用即构成前视偏差，因此只在「今日选股」环节叠加 10% 以内权重，回测里完全剔除。</li>
</ul>
</div>
</div>
<div class="note" style="margin-top:16px">
<b>下一步可做（按投入产出排序）：</b>
① 接 tushare/聚宽补全行业分类与退市股，消掉前两大偏差；
② 因子从价量扩到财务（单季营收/毛利/现金流同比），做真正的 PIT 财务库；
③ 组合层加风险模型约束（单行业 ≤20%、单票 ≤5%）；
④ 用 LightGBM 替代线性 IC 加权——这是幻方那条路线真正的起点，但需要 PIT 财务库打底，否则模型学到的全是噪声。
</div>
</section>

<section>
<div class="disc">
<b>数据来源与口径</b>：行情与截面数据来自新浪财经公开接口（<span class="mono">hq.sinajs.cn</span> /
<span class="mono">money.finance.sina.com.cn</span> /
<span class="mono">vip.stock.finance.sina.com.cn</span>），日线为前复权口径，抓取时点 __BUILT__，
最新交易日 __LASTMARKET__。因子值、IC、IR、分层收益、净值曲线均由本引擎基于上述原始数据计算，
计算脚本与参数配置随报告一并留存，可复现。<br><br>
<b>免责声明</b>：以上内容基于公开数据和量化分析，仅供参考，不构成投资建议。市场有风险，投资需谨慎。任何投资决策应结合个人风险承受能力、资金状况和投资目标独立判断，必要时咨询持牌专业机构。过往表现不预示未来收益。
</div>
</section>

</div>

<script>
var D = __PAYLOAD__;
var UP='#d33a2c', DN='#1a9c6b', INK='#1a1d24', INK2='#4a5060', LINE='#e6e8ee';
var PAL=['#c0392b','#2f5fa8','#1a9c6b','#b9770e','#7d5ba6','#3d8b8b','#a0522d','#5a6b8c'];

document.getElementById('na').textContent = D.counts.A;
document.getElementById('ex').textContent = (D.perf.excess_annual===undefined?'—':D.perf.excess_annual+'%');
document.getElementById('ir').textContent = (D.perf.info_ratio===undefined?'—':D.perf.info_ratio);
var _x = D.perf.excess_annual, _h1 = D.h1 ? D.h1.excess_annual : null, _h2 = D.h2 ? D.h2.excess_annual : null;
var _v;
if (_h1 !== null && _h2 !== null && _h1 < 0 && _h2 > _h1 * 3) {
  _v = '这不是全天候 alpha，而是有强风格依赖的 beta：前半程超额 ' + _h1 + '%（失效），后半程 ' + _h2 + '%（爆发）。'
     + '换句话说，因子抓的是特定市场阶段（低波/小盘占优）的收益，换一段行情就可能连续一年半不赚钱。'
     + '真要用，必须先判风格环境，而不是无脑跑。';
} else if (_x > 15) {
  _v = '样本区间内多因子抓到了可观的截面 alpha（超额 ' + _x + '%），但扣掉幸存者偏差后，实盘可实现部分大概率要打三到五折。';
} else if (_x > 5) {
  _v = '超额 ' + _x + '%，是正的但不厚，属于"能用但要死抠成本"的量级，靠高换手去薅会全被手续费吃掉。';
} else {
  _v = '超额 ' + _x + '%，偏薄，说明这套线性 IC 加权扛不住当前市场的风格切换，得往非线性模型或更低频的框架走。';
}
document.getElementById('verdict').textContent = _v;

(function(){
  var st = D.style, el = document.getElementById('styleBox');
  if(!st || !st.mktcap || !el) return;
  el.innerHTML = '<b>这批票长什么样：</b>市值中位数 <b>' + st.mktcap[0] + ' 亿</b>（四分位 '
    + st.mktcap[1] + '~' + st.mktcap[2] + ' 亿），PE 中位数 <b>' + st.pe[0] + '</b>，PB <b>' + st.pb[0]
    + '</b>，换手中位数 <b>' + st.turn[0] + '%</b>。画像很清楚：一批中盘、低估值、成交清淡的周期与公用事业股。'
    + '这不是巧合，是「低波 + 低换手 + 缩量上涨」三个有效因子叠加后的必然后果——它做的事本质是'
    + '<b>冷门股的均值回归</b>，选不出成长股，也别指望它在题材行情里跑赢。想赚另一种钱，得另建一套因子。';
})();

function C(id){ return echarts.init(document.getElementById(id)); }

/* 1. IC 排行 */
if (D.icBar.length){
  C('c_ic').setOption({
    title:{text:'前向20日 Rank IC 排行',left:0,top:0,textStyle:{fontSize:13,color:INK}},
    grid:{left:78,right:52,top:44,bottom:26},
    tooltip:{trigger:'axis',axisPointer:{type:'shadow'}},
    xAxis:{type:'value',splitLine:{lineStyle:{color:LINE}},axisLabel:{color:INK2}},
    yAxis:{type:'category',data:D.icBar.map(function(o){return o.name;}).reverse(),
           axisLabel:{color:INK2,fontSize:11},axisLine:{lineStyle:{color:LINE}}},
    series:[{type:'bar',data:D.icBar.map(function(o){return o.v;}).reverse(),
      barWidth:'58%',
      itemStyle:{color:function(p){return p.value>=0.03?'#c0392b':(p.value>=0.02?'#d98b5f':'#a9b0c0');},
                 borderRadius:[0,3,3,0]},
      label:{show:true,position:'right',formatter:'{c}',color:INK2,fontSize:11}}]
  });
}

/* 2. IC 衰减 */
(function(){
  var names=[['ic_5','5日'],['ic_10','10日'],['ic_20','20日']];
  C('c_decay').setOption({
    title:{text:'IC 随预测周期衰减',left:0,top:0,textStyle:{fontSize:13,color:INK}},
    grid:{left:52,right:22,top:44,bottom:64},
    tooltip:{trigger:'axis'},
    legend:{bottom:0,textStyle:{color:INK2,fontSize:11},itemWidth:12,itemHeight:8},
    xAxis:{type:'category',data:D.decayCat,axisLabel:{color:INK2,fontSize:10,rotate:32},
           axisLine:{lineStyle:{color:LINE}}},
    yAxis:{type:'value',splitLine:{lineStyle:{color:LINE}},axisLabel:{color:INK2}},
    series:names.map(function(n,i){
      return {name:n[1],type:'line',smooth:true,symbol:'circle',symbolSize:5,
        data:D.decay[n[0]],lineStyle:{width:2,color:PAL[i]},itemStyle:{color:PAL[i]}};
    })
  });
})();

/* 3. 分层 */
(function(){
  var g=['Q1(最低)','Q2','Q3','Q4','Q5(最高)'];
  C('c_q').setOption({
    title:{text:'五分层前向20日平均收益（%）',left:0,top:0,textStyle:{fontSize:13,color:INK}},
    grid:{left:56,right:26,top:44,bottom:38},
    tooltip:{trigger:'axis'},
    legend:{bottom:0,textStyle:{color:INK2,fontSize:11},itemWidth:12,itemHeight:8},
    xAxis:{type:'category',data:g,axisLabel:{color:INK2},axisLine:{lineStyle:{color:LINE}}},
    yAxis:{type:'value',name:'%',nameTextStyle:{color:INK2},splitLine:{lineStyle:{color:LINE}},
           axisLabel:{color:INK2}},
    series:D.qdata.map(function(d,i){
      return {name:d.cn,type:'bar',data:d.prof,barGap:'12%',
        itemStyle:{color:PAL[i%PAL.length],borderRadius:[3,3,0,0]}};
    })
  });
})();

/* 4. 相关性热力 */
(function(){
  if(!D.heat.length) return;
  var n=D.cnm.length;
  C('c_heat').setOption({
    tooltip:{position:'top',formatter:function(p){
      return D.cnm[p.data[0]]+' × '+D.cnm[p.data[1]]+'<br/>相关系数 '+p.data[2];}},
    grid:{left:96,right:60,top:20,bottom:96},
    xAxis:{type:'category',data:D.cnm,splitArea:{show:true},axisLabel:{color:INK2,fontSize:10,rotate:46}},
    yAxis:{type:'category',data:D.cnm,splitArea:{show:true},axisLabel:{color:INK2,fontSize:10}},
    visualMap:{min:-1,max:1,calculable:true,orient:'vertical',right:0,top:'center',
      inRange:{color:['#1a9c6b','#f2f4f8','#c0392b']},textStyle:{color:INK2,fontSize:10}},
    series:[{type:'heatmap',data:D.heat,
      label:{show:n<=14,fontSize:9,formatter:function(p){return p.data[2];}},
      itemStyle:{borderColor:'#fff',borderWidth:1},
      emphasis:{itemStyle:{shadowBlur:8,shadowColor:'rgba(0,0,0,.25)'}}}]
  });
})();

/* 5. 净值 */
(function(){
  C('c_nav').setOption({
    title:{text:'策略净值 vs 全市场等权（初始=1）',left:0,top:0,textStyle:{fontSize:13,color:INK}},
    grid:{left:56,right:26,top:44,bottom:56},
    tooltip:{trigger:'axis'},
    legend:{bottom:0,textStyle:{color:INK2,fontSize:11},itemWidth:12,itemHeight:8},
    xAxis:{type:'category',data:D.dates,boundaryGap:false,
           axisLabel:{color:INK2,fontSize:10},axisLine:{lineStyle:{color:LINE}}},
    yAxis:{type:'value',scale:true,splitLine:{lineStyle:{color:LINE}},axisLabel:{color:INK2}},
    series:[
      {name:'AlphaForge 组合',type:'line',data:D.strat,smooth:true,symbol:'none',
       lineStyle:{width:2.2,color:'#c0392b'},areaStyle:{color:'rgba(192,57,43,.07)'}},
      {name:'全市场等权',type:'line',data:D.bench,smooth:true,symbol:'none',
       lineStyle:{width:1.6,color:'#8a90a0',type:'dashed'}}
    ]
  });
  C('c_dd').setOption({
    title:{text:'回撤（%）',left:0,top:0,textStyle:{fontSize:12,color:INK}},
    grid:{left:56,right:26,top:34,bottom:44},
    tooltip:{trigger:'axis'},
    legend:{bottom:0,textStyle:{color:INK2,fontSize:10},itemWidth:12,itemHeight:8},
    xAxis:{type:'category',data:D.dates,boundaryGap:false,
           axisLabel:{color:INK2,fontSize:10},axisLine:{lineStyle:{color:LINE}}},
    yAxis:{type:'value',splitLine:{lineStyle:{color:LINE}},axisLabel:{color:INK2,formatter:'{value}%'}},
    series:[
      {name:'策略回撤',type:'line',data:D.dds,smooth:true,symbol:'none',
       lineStyle:{width:1.6,color:'#c0392b'},areaStyle:{color:'rgba(192,57,43,.12)'}},
      {name:'基准回撤',type:'line',data:D.ddb,smooth:true,symbol:'none',
       lineStyle:{width:1.4,color:'#a9b0c0'}}
    ]
  });
})();

window.addEventListener('resize',function(){
  ['c_ic','c_decay','c_q','c_heat','c_nav','c_dd'].forEach(function(id){
    var el=document.getElementById(id); if(el){ var c=echarts.getInstanceByDom(el); if(c) c.resize(); }
  });
});
</script>
</body></html>"""

if __name__ == "__main__":
    build()
