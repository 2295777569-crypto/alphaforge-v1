# -*- coding: utf-8 -*-
"""sim.py 盈亏三分口径 + T+1 阻塞 + 清仓台账 单元测试（临时沙箱，不碰真实账户）

迁移来源：quant/_chk/test_sim_pnl.py（32 项，Phase 6 期间对 quant/ 的 sim 全量通过）。
本文件是它在 quant_v1/（V1.0 冻结版）上的迁移版，适配点如下（其余逻辑逐行保持原样）：

  1. BASE 指向 quant_v1（本文件位于 quant_v1/tests/，相对定位自动生效）。
  2. sim.trade_window_state / quotes.freshness_check 打桩放行——
     交易窗口闸门与行情新鲜度（F6）由 test_v1_fixes.py 专项覆盖，
     本套件聚焦盈亏口径 / T+1 / 台账 / 列迁移，不重复测闸门。
  3. sim.stock_info_map 打桩为"每票一个独立行业"——
     真实 stock_info.pkl 的行业分布会让本套件的 20 只虚拟测试票
     触发 F8 行业集中约束（这是 V1.0 新增的正确行为，但会让本套件
     无法验证它本来要验证的仓位/阻塞逻辑）。F8 约束由
     test_v1_fixes.py t_f8_constraint 专项覆盖。
  4. trades.csv 列数断言 13 → 14（V1.0 增加了"订单号"列）。

运行：python tests/test_sim_pnl_v1.py
"""
import os, sys, json, shutil, tempfile, datetime as dt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # quant_v1/
sys.path.insert(0, BASE)

import pandas as pd
import sim

sim.GATE_ENABLED = False      # 本测试只验证盈亏口径，不测交易窗口闸门（闸门见 test_v1_fixes.py）

# —— 适配 2：闸门打桩（窗口/F6 均由 test_v1_fixes.py 专项覆盖）——
sim.trade_window_state = lambda now=None: (True, "")
sim.quotes.freshness_check = lambda *a, **k: (True, "")

TMP = tempfile.mkdtemp(prefix="sim_test_v1_")
sim.SIM = os.path.join(TMP, "sim")
sim.DATA = os.path.join(BASE, "data")
sim.OUT = os.path.join(TMP, "out")
sim.ACC = os.path.join(sim.SIM, "account.json")
sim.TRD = os.path.join(sim.SIM, "trades.csv")
sim.NAVF = os.path.join(sim.SIM, "nav.csv")
sim.CLOSED = os.path.join(sim.SIM, "closed.csv")
os.makedirs(sim.SIM, exist_ok=True)
os.makedirs(sim.OUT, exist_ok=True)

# —— 适配 3：每票一个独立行业（F8 约束可行性；真实行业分布见 stock_info.pkl）——
_TEST_CODES = ["60%04d" % i for i in range(1000, 1020)] + \
              ["00%04d" % i for i in range(2000, 2020)] + \
              ["600519", "000001"]
_si = pd.DataFrame([{"code": c, "name": "测试股" + c, "board": "main",
                     "limit_pct": 0.10, "is_st": False, "list_date": None,
                     "delist_date": None,
                     "industry": "测试行业" + str(k), "industry_code": "T"}
                    for k, c in enumerate(_TEST_CODES)]).set_index("code")
sim.stock_info_map = lambda: _si

# 固定价格，不走网络
PX = {"sh600519": 10.00, "sz000001": 5.00}
sim._px = lambda sym, fallback=None: (PX[sym], "测试股" + sym[-4:])
sim.quotes._norm = lambda s: ("sh" + s if s[0] in "56" else "sz" + s) if len(s) == 6 else s
def _fake_fetch(syms):
    return {s: {"name": "测试股" + s[-4:], "price": PX.get(s, 10.0),
                "prev_close": PX.get(s, 10.0), "chg": 0.0, "open": PX.get(s, 10.0),
                "high": PX.get(s, 10.0), "low": PX.get(s, 10.0), "vol": 1, "amt": 1}
            for s in syms}


sim.quotes.fetch = _fake_fetch
sim.last_close_map = lambda: dict(PX)

ok_cnt, fail_cnt = 0, 0


def ck(name, cond, extra=""):
    global ok_cnt, fail_cnt
    if cond:
        ok_cnt += 1
        print(f"  [PASS] {name}")
    else:
        fail_cnt += 1
        print(f"  [FAIL] {name}  {extra}")


print("\n=== 1) 建仓 ===")
st = sim.init_account(1_000_000.0, reset=True)
sim.buy(st, "600519", 1000, reason="测试买入")
p = st["positions"]["sh600519"]
buy_fee = sim.fee_of(10.00 * 1000, "buy")          # max(10000*2.5e-4, 5) = 5.0
ck("买入成本含佣金", abs(p["cost"] - (10000 + buy_fee) / 1000) < 1e-6,
   f"cost={p['cost']} expect={(10000+buy_fee)/1000}")
ck("现金正确扣减", abs(st["cash"] - (1_000_000 - 10000 - buy_fee)) < 1e-6, f"cash={st['cash']}")

print("\n=== 2) T+1 拦截（当日买入不可卖）===")
ok, res = sim.sell(st, "600519", 1000, reason="当日反手卖")
ck("T+1 返回 False", ok is False)
ck("失败原因可读", isinstance(res, dict) and res.get("blocked") and "T+1" in res["reason"], str(res))
ck("msgs = " + sim.msg_of(res), True)
ck("持仓未变", st["positions"]["sh600519"]["shares"] == 1000)

print("\n=== 3) 隔日卖出 → 实现盈亏 + 清仓台账 ===")
st["positions"]["sh600519"]["buy_date"] = (dt.date.today() - dt.timedelta(days=3)).isoformat()
st["positions"]["sh600519"]["open_date"] = (dt.date.today() - dt.timedelta(days=3)).isoformat()
sim.save(st)
PX["sh600519"] = 12.00                       # 涨到 12
ok, res = sim.sell(st, "600519", 1000, reason="止盈")
sell_fee = sim.fee_of(12.00 * 1000, "sell")  # max(12000*2.5e-4,5)=5.0 + 12000*5e-4=6.0 => 11.0
want_net = 12000 - (10000 + buy_fee) - sell_fee
ck("卖出成功", ok is True, str(res))
ck("净盈亏正确(扣双边费)", abs(res["net"] - want_net) < 0.02, f"net={res['net']} want={want_net}")
ck("毛盈亏=卖额-买成本额", abs(res["gross"] - (12000 - (10000 + buy_fee))) < 0.02, str(res["gross"]))
ck("持股天数=3", res["days"] == 3, str(res["days"]))
ck("标记为清仓", res["closing"] is True)
ck("持仓已清空", "sh600519" not in st["positions"])

trd = pd.read_csv(sim.TRD, encoding="utf-8-sig", dtype={"代码": str})
ck("trades.csv 有 14 列（含订单号）", trd.shape[1] == len(sim.TRD_FIELDS) == 14,
   str(list(trd.columns)))
ck("流水记录了实现盈亏", abs(float(trd.iloc[-1]["实现盈亏"]) - want_net) < 0.02,
   str(trd.iloc[-1].to_dict()))

cl = pd.read_csv(sim.CLOSED, encoding="utf-8-sig", dtype={"代码": str})
ck("closed.csv 已生成", os.path.exists(sim.CLOSED) and len(cl) == 1)
ck("清仓记录收益率>0", float(cl.iloc[0]["收益率%"]) > 0, str(cl.iloc[0].to_dict()))
print("    closed.csv 内容：", cl.iloc[0].to_dict())

print("\n=== 4) snapshot 盈亏三分 ===")
sim.buy(st, "000001", 2000, reason="测试买入2")
PX["sz000001"] = 5.50
s = sim.snapshot(st)
ck("已实现 = 卖出净盈亏", abs(s["realized_net"] - want_net) < 0.02,
   f"{s['realized_net']} vs {want_net}")
ck("浮动盈亏 = 市值-成本", abs(s["floating_pnl"] - (2000 * 5.50 - s["cost_sum"])) < 0.02,
   f"float={s['floating_pnl']} cost={s['cost_sum']}")
ck("总资产=现金+市值", abs(s["total"] - (s["cash"] + s["mv"])) < 0.02)
print(f"    已实现 {s['realized_net']:+,.2f} | 浮动 {s['floating_pnl']:+,.2f} | "
      f"总盈亏 {s['total_pnl']:+,.2f} ({s['total_ret']:+.2f}%)")

print("\n=== 5) 亏本卖出也记账（模拟隔日）===")
st2 = json.load(open(sim.ACC, encoding="utf-8"))
st2["positions"]["sz000001"]["buy_date"] = (dt.date.today() - dt.timedelta(days=5)).isoformat()
json.dump(st2, open(sim.ACC, "w", encoding="utf-8"), ensure_ascii=False)
st2 = sim.load()
PX["sz000001"] = 4.00
ok, res2 = sim.sell(st2, "000001", 2000, reason="止损")
ck("亏损笔也记录", ok and res2["net"] < 0, str(res2))
cl2 = pd.read_csv(sim.CLOSED, encoding="utf-8-sig")
ck("closed.csv 累计 2 笔", len(cl2) == 2)
rz = sim.realized_summary()
ck("汇总笔数=2", rz["n"] == 2, str(rz["n"]))
ck("汇总胜率=50%", rz["win"] == 1, str(rz["win"]))
ck("汇总净额=两笔之和", abs(rz["net"] - (want_net + res2["net"])) < 0.02,
   f"{rz['net']} vs {want_net + res2['net']}")

print("\n=== 6) 迁移旧版 9 列 trades.csv ===")
old = os.path.join(TMP, "trades_old.csv")
with open(old, "w", encoding="utf-8-sig") as f:
    f.write("时间,代码,名称,方向,股数,价格,金额,费用,原因\n")
    f.write("2026-10-20 16:20:14,603977,国泰集团,买入,2900,10.12,29348.0,7.34,按清单调仓\n")
sim.TRD = old
sim._migrate_trades()
d = pd.read_csv(old, encoding="utf-8-sig", dtype={"代码": str})
ck("旧文件补齐到 14 列", d.shape[1] == 14, str(list(d.columns)))
ck("旧数据未丢", d.iloc[0]["名称"] == "国泰集团" and int(d.iloc[0]["股数"]) == 2900)

print("\n=== 7) rebalance：T+1 阻塞不静默 + 不超目标仓位 ===")
sim.TRD = os.path.join(sim.SIM, "trades.csv")
st3 = sim.init_account(1_000_000.0, reset=True)
if os.path.exists(sim.CLOSED):
    os.remove(sim.CLOSED)
PK = os.path.join(sim.OUT, "picks.csv")
# 老清单 20 只
old_list = ["60%04d" % i for i in range(1000, 1020)]
new_list = ["00%04d" % i for i in range(2000, 2020)]
for c in old_list + new_list:
    PX[sim.quotes._norm(c)] = 10.0
pd.DataFrame({"代码": old_list, "名称": ["O" + c for c in old_list],
              "综合分": [1.0] * 20}).to_csv(PK, index=False, encoding="utf-8-sig")
sim.market_position = lambda: (0.60, {})
ok, msg = sim.rebalance(st3)
ck("首次调仓成功", ok, msg)
ck("仓位≈60%", 55 <= sim.snapshot(st3)["pos_ratio"] <= 62,
   f"{sim.snapshot(st3)['pos_ratio']}%")

# 换成全新清单 → 全部 T+1 阻塞
pd.DataFrame({"代码": new_list, "名称": ["N" + c for c in new_list],
              "综合分": [1.0] * 20}).to_csv(PK, index=False, encoding="utf-8-sig")
before_ratio = sim.snapshot(st3)["pos_ratio"]
ok, msg = sim.rebalance(st3)
print("    rebalance msg:", msg)
after = sim.snapshot(st3)
ck("提示了 T+1 阻塞数量", "没能卖出" in msg and "20" in msg, msg)
ck("detail 存进 account.json", "last_rebalance" in sim.load()
   and len(sim.load()["last_rebalance"]["blocked"]) == 20,
   str(list(sim.load().get("last_rebalance", {}).keys())))
ck("未因加仓把仓位推高", after["pos_ratio"] <= before_ratio + 1.0,
   f"{before_ratio}% -> {after['pos_ratio']}%")

print("\n=== 8) nav.csv 不重复写 ===")
n1 = len(pd.read_csv(sim.NAVF, encoding="utf-8-sig"))
sim.mark(st3); sim.mark(st3); sim.mark(st3)
n2 = len(pd.read_csv(sim.NAVF, encoding="utf-8-sig"))
ck("同一快照不重复落净值", n2 - n1 <= 1, f"{n1} -> {n2}")

shutil.rmtree(TMP, ignore_errors=True)
print(f"\n===== 通过 {ok_cnt} / 失败 {fail_cnt} =====\n")
sys.exit(1 if fail_cnt else 0)
