# -*- coding: utf-8 -*-
"""
AlphaForge 启动器 —— 双击「启动.bat」即进入本菜单
只为一个人服务：不想敲命令行的时候。
"""
import os
import sys
import subprocess
import time
import json

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Windows 控制台启用 ANSI 颜色（否则 \033 会显示成 ←[31m）
if os.name == "nt":
    try:
        import ctypes
        _k = ctypes.windll.kernel32
        _k.SetConsoleMode(_k.GetStdHandle(-11), 7)
        _k.SetConsoleTitleW("AlphaForge 量化工厂")
    except Exception:
        pass

BASE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
OUT = os.path.join(BASE, "output")
REPORT = os.path.join(OUT, "AlphaForge_研报.html")


def c(txt, color=""):
    m = {"r": "\033[31m", "g": "\033[32m", "y": "\033[33m", "b": "\033[36m",
         "d": "\033[90m", "w": "\033[97m"}
    return f"{m.get(color,'')}{txt}\033[0m"


def run(script, args=None):
    """实时透传子进程输出（中文不乱码）"""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    cmd = [PY, "-u", os.path.join(BASE, script)] + (args or [])
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=BASE, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", bufsize=1)
    for line in p.stdout:
        print("   " + line.rstrip())
    rc = p.wait()
    print(c(f"   ── 用时 {time.time()-t0:.0f}s，退出码 {rc}", "g" if rc == 0 else "r"))
    return rc


def open_report():
    if os.path.exists(REPORT):
        os.startfile(REPORT)
        print(c("   已打开报告：" + REPORT, "g"))
    else:
        print(c("   还没有报告，先跑一次 [1]", "y"))


def export_excel():
    import pandas as pd
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    pk = os.path.join(OUT, "picks.csv")
    fv = os.path.join(OUT, "factor_eval.csv")
    if not os.path.exists(pk):
        print(c("   没有 picks.csv，先跑一次 [1]", "y"))
        return
    df = pd.read_csv(pk)
    wb = Workbook()
    thin = Side(style="thin", color="D9DDE5")
    bd = Border(left=thin, right=thin, top=thin, bottom=thin)

    # ---- Sheet1 今日选股 ----
    ws = wb.active
    ws.title = "今日选股"
    ws["A1"] = "AlphaForge 今日选股清单"
    ws["A1"].font = Font(size=15, bold=True)
    ws["A2"] = f"数据时点：{time.strftime('%Y-%m-%d %H:%M')}　共 {len(df)} 只　（因子权重=滚动250日IC加权）"
    ws["A2"].font = Font(size=10, color="7A8090")

    cols = ["rank", "代码", "名称", "现价", "当日涨跌%", "总市值亿", "PE", "PB",
            "换手%", "综合分", "分位%", "主要加分", "主要减分"]
    hdr = ["排名", "代码", "名称", "现价", "当日涨跌%", "总市值(亿)", "PE", "PB",
           "换手%", "综合分", "分位%", "主要加分项", "主要减分项"]
    for j, h in enumerate(hdr, 1):
        cel = ws.cell(row=4, column=j, value=h)
        cel.font = Font(bold=True, color="FFFFFF", size=10)
        cel.fill = PatternFill("solid", fgColor="2B3A55")
        cel.alignment = Alignment(horizontal="center", vertical="center")
        cel.border = bd

    for i, (_, r) in enumerate(df.iterrows(), 5):
        for j, colname in enumerate(cols, 1):
            v = r.get(colname)
            if pd.isna(v):
                v = None
            cel = ws.cell(row=i, column=j, value=v)
            cel.border = bd
            cel.font = Font(size=10)
            if colname == "当日涨跌%":
                cel.font = Font(size=10, bold=True,
                                color="C0392B" if (v or 0) > 0 else ("1A9C6B" if (v or 0) < 0 else "444444"))
            if colname == "综合分":
                cel.font = Font(size=10, bold=True, color="C0392B")
            if colname in ("代码",):
                cel.alignment = Alignment(horizontal="center")
                cel.number_format = "@"
            if colname in ("rank", "名称"):
                cel.alignment = Alignment(horizontal="center" if colname == "rank" else "left")

    widths = [5, 9, 12, 9, 11, 12, 8, 8, 9, 9, 8, 42, 34]
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = "A5"
    ws.row_dimensions[4].height = 22

    # ---- Sheet2 因子有效性 ----
    if os.path.exists(fv):
        f = pd.read_csv(fv)
        ws2 = wb.create_sheet("因子有效性")
        keep = ["factor", "cn", "group", "ic_5", "ic_10", "ic_20", "ir_20",
                "win_20", "mono", "q5_q1", "grade", "pit_safe"]
        keep = [k for k in keep if k in f.columns]
        names = {"factor": "因子", "cn": "中文名", "group": "类别", "ic_5": "IC(5日)",
                 "ic_10": "IC(10日)", "ic_20": "IC(20日)", "ir_20": "IR(20日)",
                 "win_20": "胜率%", "mono": "单调性", "q5_q1": "Q5-Q1%",
                 "grade": "评级", "pit_safe": "可回测"}
        ws2["A1"] = "因子有效性总表（Rank IC / IR / 胜率 / 分层单调性）"
        ws2["A1"].font = Font(size=13, bold=True)
        for j, k in enumerate(keep, 1):
            cel = ws2.cell(row=3, column=j, value=names.get(k, k))
            cel.font = Font(bold=True, color="FFFFFF", size=10)
            cel.fill = PatternFill("solid", fgColor="2B3A55")
            cel.alignment = Alignment(horizontal="center")
            cel.border = bd
        for i, (_, r) in enumerate(f[keep].iterrows(), 4):
            for j, k in enumerate(keep, 1):
                v = r[k]
                if pd.isna(v):
                    v = None
                cel = ws2.cell(row=i, column=j, value=v)
                cel.border = bd
                cel.font = Font(size=10)
                if k == "grade":
                    g = str(r.get("grade", ""))
                    fill = "FDEBEA" if g.startswith("A") else ("FFF6E5" if g.startswith("B") else "EFF1F5")
                    cel.fill = PatternFill("solid", fgColor=fill)
                    cel.font = Font(size=10, bold=True)
                if k in ("ic_5", "ic_10", "ic_20", "ir_20", "mono", "q5_q1"):
                    cel.number_format = "0.000"
        w2 = [14, 15, 11, 10, 10, 10, 10, 9, 9, 10, 10, 9]
        for j, w in enumerate(w2[:len(keep)], 1):
            ws2.column_dimensions[get_column_letter(j)].width = w
        ws2.freeze_panes = "A4"

    path = os.path.join(OUT, "AlphaForge_选股清单.xlsx")
    wb.save(path)
    os.startfile(path)
    print(c("   已导出并打开：" + path, "g"))


def show_params():
    p = os.path.join(BASE, "config.yaml")
    print(c("\n   参数文件：config.yaml", "b"))
    print("   " + "─" * 56)
    with open(p, encoding="utf-8") as f:
        for line in f:
            s = line.rstrip()
            if s.strip().startswith("#") or not s.strip():
                print(c("   " + s, "d"))
            else:
                print("   " + s)
    print("   " + "─" * 56)
    print(c("   改完存盘，回到菜单选 [2] 重算。", "y"))
    print(c("   常用：backtest.top_n（持仓只数）、rebalance_days（调仓间隔）、", "d"))
    print(c("        evaluate.min_ic（因子门槛，调高=更严格，进池因子更少）", "d"))
    if os.name == "nt":
        os.startfile(p)


def check_env():
    ok = True
    if not os.path.exists(os.path.join(BASE, "data", "daily.pkl")):
        print(c("   ⚠ 还没有本地数据，第一次请选 [1]（会先下载约 1 分钟）", "y"))
        ok = False
    try:
        import pandas  # noqa
    except ImportError:
        print(c("   ✗ 缺 pandas，请先装：pip install pandas numpy scipy pyyaml openpyxl", "r"))
        ok = False
    return ok


MENU = """
  ╔════════════════════════════════════════════════════════╗
  ║   AlphaForge · A股多因子量化工厂                       ║
  ║   5000只股票 → 27个因子 → IC检验 → 打分 → Top20清单    ║
  ╚════════════════════════════════════════════════════════╝

   [1]  增量更新数据 → 重算 → 打开报告   ◀ 每天收盘后跑这个
   [2]  不更新数据，只重算 → 打开报告      ◀ 改完参数用这个
   [3]  只打开最新报告
   [4]  导出今日选股清单为 Excel（带条件格式）
   [5]  查看 / 修改参数
   ── 模拟盘 ──────────────────────────────
   [6]  初始化 / 重置模拟账户（默认 100 万）
   [7]  按今日清单 + 大盘状态调仓
   [8]  查看模拟账户持仓
   [9]  启动盘中作战台（实时面板，浏览器打开）
   [10] 开机自启开关（登录后自动起面板）
   [11] 全量重建数据（慢，约 1 分钟；怀疑历史数据有问题时用）
   [0]  退出
"""


def main():
    while True:
        os.system("cls" if os.name == "nt" else "clear")
        print(c(MENU, "w" if os.name != "nt" else ""))
        if os.path.exists(REPORT):
            mt = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(REPORT)))
            print(c(f"   当前报告生成于 {mt}", "d"))
        else:
            print(c("   尚未生成报告", "y"))
        print()
        ch = input("   请选择 [0-11]：").strip()

        if ch == "1":
            print(c("\n   ▶ 开始：增量更新数据（只补落后票，约 30 秒）\n", "b"))
            rc = run("fetch.py", ["--incremental"])
            if rc == 3:      # STALE：数据确实落后
                print(c("\n   ⚠ 数据不是最新的。仍要用旧数据选股吗？", "y"))
                if input("   继续？[y/N]：").strip().lower() != "y":
                    continue
            elif rc == 4:    # PENDING + strict
                print(c("\n   ⚠ 上游还没发布当日 K 线，16:00 之后再跑一次更稳。", "y"))
                if input("   仍要继续？[y/N]：").strip().lower() != "y":
                    continue
            elif rc != 0:
                input("   数据采集失败，回车返回。")
                continue
            print(c("\n   ▶ 开始：因子检验 + 回测 + 选股（约 2 分钟）\n", "b"))
            if run("run_all.py") != 0:
                input("   计算失败，回车返回。")
                continue
            print(c("\n   ▶ 开始：生成报告\n", "b"))
            run("html_report.py")
            open_report()
            input("\n   全部完成，回车返回菜单。")

        elif ch == "2":
            if not check_env():
                input("   回车返回。")
                continue
            print(c("\n   ▶ 开始：因子检验 + 回测 + 选股（约 2 分钟）\n", "b"))
            if run("run_all.py") != 0:
                input("   计算失败，回车返回。")
                continue
            print(c("\n   ▶ 开始：生成报告\n", "b"))
            run("html_report.py")
            open_report()
            input("\n   完成，回车返回菜单。")

        elif ch == "3":
            open_report()
            time.sleep(1)

        elif ch == "4":
            try:
                export_excel()
            except Exception as e:
                print(c(f"   导出失败：{e}", "r"))
            input("\n   回车返回菜单。")

        elif ch == "5":
            show_params()
            input("\n   回车返回菜单。")

        elif ch == "6":
            import sim as SM
            try:
                cash = float(input("   初始资金（回车=100万）：").strip() or 1000000)
            except ValueError:
                cash = 1000000
            SM.init_account(cash, reset=True)
            print(c(f"   模拟账户已初始化：{cash:,.0f} 元。真实费率：佣金万2.5(最低5元)+卖出印花税万5，T+1，整手。", "g"))
            input("\n   回车返回菜单。")

        elif ch == "7":
            import sim as SM
            st = SM.init_account()
            try:
                # 先亮出数据日期，避免拿过期清单下单
                try:
                    m = json.load(open(os.path.join(BASE, "data", "meta.json"), encoding="utf-8"))
                    print(c(f"   数据截止 {m.get('last_date')}"
                            f"（新鲜度 {m.get('freshness', '-')}）", "d"))
                except Exception:
                    pass
                ok_win, why = SM.trade_window_state()
                if not ok_win:
                    print(c(f"   ⛔ {why}", "y"))
                    if input("   仍要强制按收盘价记账？[y/N]：").strip().lower() != "y":
                        continue
                ok, msg = SM.rebalance(st, force=not ok_win)
                print(c(("   " if ok else "   ✗ ") + msg, "g" if ok else "r"))
                if ok:
                    SM.show(st)
            except Exception as e:
                print(c(f"   失败：{e}", "r"))
            input("\n   回车返回菜单。")

        elif ch == "8":
            import sim as SM
            st = SM.init_account()
            SM.show(st)
            input("   回车返回菜单。")

        elif ch == "9":
            print(c("\n   ▶ 启动盘中作战台（浏览器将自动打开 http://127.0.0.1:8777）", "b"))
            print(c("   关闭本窗口或 Ctrl+C 即停止面板。", "d"))
            env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
            subprocess.call([PY, "-u", os.path.join(BASE, "live.py")], cwd=BASE, env=env)
            print(c("   面板已停止。", "y"))
            input("   回车返回菜单。")

        elif ch == "10":
            import autostart as AS
            print(c(f"\n   当前状态：{AS.status()}", "b"))
            print("   [o] 开启   [f] 关闭   [回车] 不改")
            k = input("   选择：").strip().lower()
            if k == "o":
                AS.on()
            elif k == "f":
                AS.off()
            input("\n   回车返回菜单。")

        elif ch == "11":
            print(c("\n   ▶ 开始：全量重建数据（全市场重下日线，约 1 分钟）\n", "b"))
            if run("fetch.py") != 0:
                input("   数据采集失败，回车返回。")
                continue
            print(c("\n   数据已重建。接着请选 [2] 重算并出报告。", "g"))
            input("\n   回车返回菜单。")

        elif ch == "0":
            print(c("\n   下次见。\n", "g"))
            break
        else:
            print(c("   没这个选项。", "r"))
            time.sleep(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n")
    except Exception as e:
        print(c(f"\n出错了：{e}", "r"))
        input("回车关闭。")
