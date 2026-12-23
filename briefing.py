"""Create the dated research note from the very same numbers as the dashboard."""

import html
import re


def plain(value):
    text = " ".join(str(value).split())
    return re.sub(r"([\\|*_`\[\]])", r"\\\1", html.escape(text))


def pct(v):
    return "—" if v is None else f"{v:.2%}"


def daily_report(result):
    d = result
    label = (
        "合成示例 · 非实际业绩"
        if d["demo"]
        else (
            "本地缓存 · 当前行业回填，存在幸存者偏差"
            if d["source"]["cache"]
            else "本地 CSV · 历史研究"
        )
    )
    if d["source"].get("market"):
        label = d["source"]["market"] + "。" + d["source"]["notice"]
    source = "导入持仓" if d["external"] else "E 组回测期末持仓"
    target = d["target"]
    lines = [
        f"# AlphaForge 研究日报 · {d['dates'][-1]}",
        "",
        f"{label}。数据截至收盘，所有收益均为历史测算。",
        "",
        f"## 年化目标 {target*100:g}%",
        "",
        "| 组合 | 全期年化 | 最大回撤 | 最近 252 日 | 滚动达标比例 |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, name in (
        ("B", "核心"),
        ("E", "12+8"),
        ("H", "动态因子"),
        ("I", "强势轮动"),
        ("J", "风控轮动"),
    ):
        stat = d["stats"][k]
        annual = d["annual"][k]
        lines.append(
            f"| {k} {name} | {pct(stat['annual'])} | {pct(stat['drawdown'])} | {pct(annual['latest'])} | {pct(annual['hit'])} |"
        )
    lines.extend(
        [
            "",
            "年化按 252 个收益日计算。滚动窗口重叠，未满 252 日不判定达标。目标不参与选股。",
        ]
    )
    cur = d["trend"]["risk"]
    section = d["validation"]
    lines.extend(
        [
            "",
            "## 轮动验证",
            "",
            f"按最新收盘重算，J 组有 {cur['votes']} 项市场条件通过，仓位预算 {pct(cur['budget'])}。"
            f"与 I 组共用 {cur['selected']} 只股票，J 的目标仓位 {pct(cur['target'])}。信号未实际执行。",
            "",
        ]
    )
    test = section["test"]
    if test:
        lines.extend(
            [
                f"从 {section['boundary']} 收盘起留出 {test['days']} 个收益日。低于 252 个收益日时不报告区间年化。",
                "",
                "| 组合 | 累计收益 | 年化 | 最大回撤 |",
                "|---|---:|---:|---:|",
            ]
        )
        for key, row in test["metrics"].items():
            lines.append(
                f"| {key} | {pct(row['total'])} | {pct(row['annual'])} | {pct(row['drawdown'])} |"
            )
        blocks = [b["returns"] for b in section["blocks"] if b["complete"]]
        if blocks:
            wins = sum(b["J"] > b["B"] for b in blocks)
            lines.extend(
                [
                    "",
                    f"共 {len(blocks)} 个完整的 126 日区间，J 跑赢 B 的有 {wins} 个。历史分段仍可能受股票池选择偏差影响。",
                ]
            )
    else:
        lines.append("前 252 个收益日只作观察，目前没有留出段。")
    if d.get("allocation"):
        mix = d["allocation"]
        z = mix["latest"]
        lines += [
            "",
            "## 动态双组合",
            "",
            f"{z['signal']} 风格为{z['mode']}，市场条件通过 {z['votes']} / 3 项。Z 组分配 {z['alpha']} 个 Alpha 名额和 {z['beta']} 个 Beta 名额。最新信号尚未执行。",
            "",
            "| 组合 | 全期年化 | 最大回撤 | 留出年化 |",
            "|---|---:|---:|---:|",
        ]
        for k, label in zip("HXYZ", ["原动态因子", "动态权重", "风格倾斜", "名额切换"]):
            row = d["stats"][k]
            out = test["metrics"][k]["annual"] if test else None
            lines.append(
                f"| {k} {label} | {pct(row['annual'])} | {pct(row['drawdown'])} | {pct(out)} |"
            )
        if "frozen" in mix:
            f = mix["frozen"]
            lines += [
                "",
                "### 独立股票池的冻结检验",
                "",
                f"{f['cutoff']} 冻结参数，{f['start']} 起空仓回放 {f['days']} 个收益日。筛选含事后信息，历史区间有重叠。",
                "",
                "| 组合 | 年化 | 最大回撤 |",
                "|---|---:|---:|",
            ]
            for k, cases in f["stress"].items():
                annual = (1 + cases[0]["total"]) ** (252 / f["days"]) - 1
                lines.append(f"| {k} | {pct(annual)} | {pct(cases[0]['drawdown'])} |")
    if d.get("riskBudget"):
        trial = d["riskBudget"]
        lines += [
            "",
            "## 个股风险预算与动态退出",
            "",
            "沿用同一成本档的 PD 名单。预算权重乘以初始退出距离最高为净值的 0.5%。实际损失可能因跳空或卖出延迟而扩大。",
            "",
            "| 组合 | 全期年化 | 最大回撤 | 留出年化 | 留出回撤 | 日均仓位 | 退出信号 | 待卖 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k, label in [
            ("PD", "原策略"),
            ("BC", "同预算等权"),
            ("BV", "个股预算"),
            ("BS", "动态止损"),
            ("BT", "止损与止盈"),
            ("BX", "预算与退出"),
        ]:
            r = d["stats"][k]
            part = test["metrics"][k] if test else {}
            daily = trial["exposure"][k]
            events = [v for v in trial["events"] if v["book"] == k]
            pending = sum(v["status"] == "待卖出" for v in events)
            lines.append(
                f"| {k} {label} | {pct(r['annual'])} | {pct(r['drawdown'])} | {pct(part.get('annual'))} | {pct(part.get('drawdown'))} | {pct(sum(daily)/len(daily))} | {len(events)} | {pending} |"
            )
        lines += [
            "",
            f"按末日收盘信号预览，共 {len(trial['picks'])} 只，预算组目标总仓位 {pct(sum(v['budget'] for v in trial['picks']))}。尚未执行。",
        ]
    if d.get("expect"):
        trial = d["expect"]
        z = trial["latest"]
        lines += [
            "",
            "## 业绩预告与兑现",
            "",
            f"{z['signal']} 收盘，{z['candidates']} 只质量成长候选中，近 90 日有有效预告 {z['forecasts']} 只，与上年同期可比 {z['pairs']} 只。",
            f"滞后财报能匹配完整预告区间 {z['matched']} 只，其中高于上限 {z['above']} 只，低于下限 {z['below']} 只。参照来自公司公告，未使用分析师预期。",
            f"市场{z['mode']}，NC 与 PY 预算 {pct(z['budget'])}。末日预览尚未成交。",
            "",
            "| 组合 | 全期年化 | 最大回撤 | 留出年化 | 留出回撤 |",
            "|---|---:|---:|---:|---:|",
        ]
        for k, label in [
            ("R50", "原保留组"),
            ("PG", "近期预告"),
            ("PD", "同期变化"),
            ("PB", "历史兑现"),
            ("PX", "预告与兑现"),
            ("NC", "原组调仓位"),
            ("PY", "组合调仓位"),
        ]:
            r = d["stats"][k]
            part = test["metrics"][k] if test else {}
            lines.append(
                f"| {k} {label} | {pct(r['annual'])} | {pct(r['drawdown'])} | {pct(part.get('annual'))} | {pct(part.get('drawdown'))} |"
            )
        if trial["windows"]:
            wins = sum(w["PY"] > w["NC"] for w in trial["windows"])
            lines.extend(
                [
                    "",
                    f"留出段共 {len(trial['windows'])} 个完整的 126 日窗口，PY 胜过同预算 NC 的窗口有 {wins} 个。",
                ]
            )
    if d.get("neutral"):
        trial = d["neutral"]
        z = trial["latest"]
        lines += [
            "",
            "## 风格与行业配额",
            "",
            f"{z['signal']} 收盘，风格{z['direction']}，市场{z['mode']}。中证 500 相对沪深 300 的 20 日和 60 日收益差分别为 {z['gap20']*100:+.2f} 和 {z['gap60']*100:+.2f} 个百分点。流通市值截至 {z['capDay']}。",
            f"若按当日信号调仓，行业配额覆盖 {z['represented']} 个行业，NX 仓位预算 {pct(z['budget'])}。预览尚未执行。",
            "",
            "| 组合 | 全期年化 | 最大回撤 | 留出年化 | 平均成交后行业偏离 |",
            "|---|---:|---:|---:|---:|",
        ]
        for k, label in [
            ("R50", "原保留组"),
            ("NS", "风格"),
            ("NI", "行业配额"),
            ("NM", "风格与配额"),
            ("NC", "原组调仓位"),
            ("NX", "组合调仓位"),
        ]:
            row = d["stats"][k]
            out = test["metrics"][k]["annual"] if test else None
            vals = [
                x["actual"]
                for x in trial["orders"]
                if x["book"] == k and x["actual"] is not None
            ]
            gap = sum(vals) / len(vals) if vals else None
            lines.append(
                f"| {k} {label} | {pct(row['annual'])} | {pct(row['drawdown'])} | {pct(out)} | {pct(gap)} |"
            )
        blocks = trial["windows"]
        if blocks:
            wins = sum(x["NX"] > x["NC"] for x in blocks)
            lines += [
                "",
                f"留出段共 {len(blocks)} 个完整的 126 日窗口，NX 跑赢同预算 NC 的窗口有 {wins} 个。",
            ]
    if d.get("regimeMix"):
        z = d["regimeMix"]["latest"]
        lines += [
            "",
            "## 市场状态与双策略分配",
            "",
            f"{z['signal']} 收盘，环境{z['mode']}，通过 {z['votes']} 项条件。SA 若在当日调仓，优先分配 {z['seats']} 个盈利筛选名额，仓位预算 {pct(z['budget'])}。预览尚未执行。",
            f"{z['candidates']} 只候选中，{z['missing']} 只缺当期扣非每股收益，{z['borrowed']} 只可引用相邻年报或半年报，仍有 {z['unresolved']} 只缺失。筛选通过数从 {z['original']} 变为 {z['qualified']}。",
            "",
            "| 组合 | 全期年化 | 最大回撤 | 留出年化 |",
            "|---|---:|---:|---:|",
        ]
        for k, label in [
            ("R50", "原保留组"),
            ("RP50", "严格筛选"),
            ("S50", "相邻财报"),
            ("SE", "固定名额"),
            ("SD", "动态名额"),
            ("SB", "固定名额调仓位"),
            ("SA", "动态名额调仓位"),
        ]:
            row = d["stats"][k]
            out = test["metrics"][k]["annual"] if test else None
            lines.append(
                f"| {k} {label} | {pct(row['annual'])} | {pct(row['drawdown'])} | {pct(out)} |"
            )
    if d.get("retention"):
        days = d["validation"]["full"]["days"]
        z = d["retention"]["latest"]
        lines += [
            "",
            "## 盈利质量与持仓保留",
            "",
            f"{z['signal']} 收盘，{z['candidates']} 只质量成长候选中有 {z['qualified']} 只通过盈利质量筛选。原候选中 {z['missingEPS']} 只缺少扣非每股收益。末日预览尚未成交。",
            "筛选缺额留现金，低仓位可能影响回撤。",
            "R30、R50 分别优先保留排名前 30、50 的实际持股。RP 先筛选盈利质量，RP30、RP50 再优先保留持股。",
            "",
            "| 组合 | 全期年化 | 最大回撤 | 留出年化 | 年化单边换手 | 单边加费 20 bp 年化 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for k in ("GQ", "R30", "R50", "RP", "RP30", "RP50"):
            row = d["stats"][k]
            out = test["metrics"][k]["annual"] if test else None
            annual = (
                (1 + d["stress"][k][-1]["total"]) ** (252 / days) - 1
                if days >= 252
                else None
            )
            lines.append(
                f"| {k} | {pct(row['annual'])} | {pct(row['drawdown'])} | {pct(out)} | {pct(row['turnover']*252/days)} | {pct(annual)} |"
            )
    if d.get("flow"):
        data = d["flow"]
        latest = data["latest"]
        lines += [
            "",
            "## 量价与行业广度",
            "",
            f"{latest['signal']} 收盘共有 {latest['candidates']} 只财报合格股票，{latest['valid']} 只量价完整，行业广度覆盖 {latest['sectors']} 个行业。末日预览尚未执行。",
            "CMF20 是成交量加权的收盘位置，无法识别实际资金净流入。行业广度为行业内 CMF20 为正的股票比例。",
            "",
            "| 组合 | 全期年化 | 最大回撤 | 留出年化 |",
            "|---|---:|---:|---:|",
        ]
        for k, label in [
            ("GQ", "质量成长"),
            ("PC", "等权位置"),
            ("PV", "成交量加权"),
            ("PI", "行业广度"),
            ("PM", "联合选股"),
        ]:
            row = d["stats"][k]
            out = test["metrics"][k]["annual"] if test else None
            lines.append(
                f"| {k} {label} | {pct(row['annual'])} | {pct(row['drawdown'])} | {pct(out)} |"
            )
    if d.get("shield"):
        z = d["shield"]
        risk = z["latest"]
        stage = "防御" if risk["guard"] else "常态"
        lines += [
            "",
            "## 质量成长防御",
            "",
            f"{risk['signal']} 收盘处于{stage}。QA 当前仓位 {pct(risk['actual'])}，次日计划{risk['action']}。若按当前信号定期调仓，目标仓位 {pct(risk['QA']*risk['base'])}。尚未执行。",
            f"调仓间共 {len(z['trims'])} 次减仓信号，实际卖出 {sum(x['sold']>0 for x in z['trims'])} 次。",
            "",
            "| 组合 | 全期年化 | 最大回撤 | 留出年化 | 年化波动 | 平均仓位 | 最长未恢复交易日 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for k in ("GQ", "QH", "QV", "QT", "QS", "QA"):
            a = d["stats"][k]
            v = z["stats"][k]
            out = test["metrics"][k]["annual"] if test else None
            lines.append(
                f"| {k} | {pct(a['annual'])} | {pct(a['drawdown'])} | {pct(out)} | {pct(v['realized'])} | {pct(v['average'])} | {v['underwater']} |"
            )
        lines += [
            "",
            "GQ 为原质量成长组合，QH 固定半仓，QV 根据波动率调仓，QT 按双指数防御，QS 同时应用两项规则，QA 还允许调仓间减仓。",
        ]
    if d.get("growth"):
        z = d["growth"]["latest"]
        lines += [
            "",
            "## 成长与行业龙头",
            "",
            f"{z['signal']} 收盘为{z['mode']}，GV 预算 {pct(z['budget'])}，目标仓位 {pct(z['target'])}。小盘成长 {z['small']} 只，行业龙头 {z['leaders']} 只。预览尚未执行。",
            f"共 {z['candidates']} 只候选，其中 {z['financial']} 只财报完整，{z['accelerations']} 只可算盈利加速，{z['surprises']} 只有同期公司预告可比。",
            "",
            "| 组合 | 全期年化 | 最大回撤 | 留出年化 | 年化单边换手 |",
            "|---|---:|---:|---:|---:|",
        ]
        for k in ("E", "FB", "GQ", "GA", "GX", "GS", "GL", "GM", "GW", "GV"):
            a = d["stats"][k]
            out = test["metrics"][k]["annual"] if test else None
            turn = a["turnover"] * 252 / d["validation"]["full"]["days"]
            lines.append(
                f"| {k} | {pct(a['annual'])} | {pct(a['drawdown'])} | {pct(out)} | {pct(turn)} |"
            )
        lines += [
            "",
            "GQ 质量成长，GA 加盈利加速，GX 加预告偏差。GS 和 GL 分别选相对小盘成长与行业龙头。GM 固定名额，GW 动态名额，GV 再调仓位。",
        ]
    if d.get("focus"):
        f = d["focus"]
        z = f["latest"]
        lines += [
            "",
            "## 前八名、行业与仓位",
            "",
            f"{z['signal']} 收盘，{z['sectors']} 个有效行业，环境条件通过 {z['votes']}/3 项。FB 预算 {pct(z['budget'])}，预览尚未执行。",
            "",
            "| 组合 | 全期年化 | 最大回撤 | 留出年化 | 年化单边换手 | 前八名平均超额 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for k in ("E", "MG", "FT", "FC", "FR", "FB"):
            a = d["stats"][k]
            out = test["metrics"][k]["annual"] if test else None
            turn = a["turnover"] * 252 / d["validation"]["full"]["days"]
            spread = f["summary"].get(k, {}).get("spread")
            lines.append(
                f"| {k} | {pct(a['annual'])} | {pct(a['drawdown'])} | {pct(out)} | {pct(turn)} | {pct(spread)} |"
            )
        lines += [
            "",
            "FT 学习前八名，FC 加行业景气，FR 调整仓位，FB 优先保留持股。前八名平均超额按随后 20 日相对候选池的等权收益计算，未扣费用。",
        ]
    if d.get("learning"):
        study = d["learning"]
        latest = study["latest"]
        status = "使用模型" if latest["MG"] else "沿用 E 排名"
        disabled = "、".join(latest["disabled"]) or "无"
        lines += [
            "",
            "## 滚动学习与因子筛选",
            "",
            f"{latest['signal']} 预览，MG {status}。共 {latest['batches']} 期、{latest['rows']} 条样本，标签截至 {latest['asOf'] or '暂无'}。暂停因子为{disabled}。尚未执行。",
            "",
            "| 组合 | 全期年化 | 最大回撤 | 留出年化 | 平均 Rank IC |",
            "|---|---:|---:|---:|---:|",
        ]
        for k in ("E", "FA", "ML", "MG", "C", "MC"):
            row = d["stats"][k]
            out = test["metrics"][k]["annual"] if test else None
            ic = study["summary"].get(k, {}).get("mean")
            value = "—" if ic is None else f"{ic:.4f}"
            lines.append(
                f"| {k} | {pct(row['annual'])} | {pct(row['drawdown'])} | {pct(out)} | {value} |"
            )
        lines += [
            "",
            "FA 仅筛选，ML 全因子训练，MG 筛选后训练。C 与 MC 用 E 和 MG 排名选择纯 Alpha。IC 仅统计模型启动后已完成的 20 日预测。",
        ]
    if d.get("recovery"):
        data = d["recovery"]
        state = d["defense"]["books"]["ST"]["latest"]
        phase = f"防御上限 {state['stage']}%" if state["guard"] else "常态"
        lines += [
            "",
            "## 反转与分批恢复",
            "",
            f"{state['signal']} 收盘处于{phase}，ST 预算 {pct(state['budget'])}，次日计划{state['action']}。尚未执行。",
            f"全期反转阶段共 {data['activeDays']} 个执行日。补仓次数按实际买入日统计，定期调仓另计。",
            "",
            "| 组合 | 全期年化 | 最大回撤 | 留出年化 | 年化单边换手 | 补仓成交日 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for key, label in (
            ("DR", "轮动防御"),
            ("RB", "反转预算"),
            ("ST", "分批补仓"),
            ("LT", "分批与保留"),
            ("LD", "仅扩大保留"),
        ):
            row = d["stats"][key]
            out = test["metrics"][key]["annual"] if test else None
            turnover = row["turnover"] * 252 / section["full"]["days"]
            bought = data["purchases"].get(key, {}).get("filled", "—")
            lines.append(
                f"| {key} {label} | {pct(row['annual'])} | {pct(row['drawdown'])} | {pct(out)} | {pct(turnover)} | {bought} |"
            )
    if d.get("sectorCycle"):
        cycle = d["sectorCycle"]
        signal = cycle["latest"]
        next_day = d["defense"]["books"]["DR"]["latest"]
        state = "防御" if next_day["guard"] else "常态"
        lines += [
            "",
            "## 行业轮动与双指数防御",
            "",
            f"{signal['signal']} 收盘，合格行业 {signal['sectors']} 个，风格偏好为{signal['preference']}。双指数处于{state}，DR 预算 {pct(next_day['budget'])}，计划{next_day['action']}。尚未执行。",
            f"全期共有 {cycle['guardDays']} 个执行日对应前一日防御信号。防御日收益包含信号发出后到成交前的涨跌。",
            "",
            "| 组合 | 全期年化 | 最大回撤 | 留出年化 | 防御日收益 |",
            "|---|---:|---:|---:|---:|",
        ]
        for key, label in (
            ("QF", "扣非盈利"),
            ("SR", "行业轮动"),
            ("SZ", "风格确认"),
            ("DR", "轮动防御"),
            ("GD", "原组防御"),
        ):
            row = d["stats"][key]
            out = test["metrics"][key]["annual"] if test else None
            lines.append(
                f"| {key} {label} | {pct(row['annual'])} | {pct(row['drawdown'])} | {pct(out)} | {pct(cycle['guardReturns'][key])} |"
            )
    if d.get("blend"):
        data = d["blend"]
        latest = d["defense"]["books"]["TU"]["latest"]
        lines += [
            "",
            "## T / U 动态组合与基本面",
            "",
            f"{latest['signal']} 收盘后 T 权重 {pct(latest['breadth'])}，U 权重 {pct(1-latest['breadth'])}，组合预算 {pct(latest['budget'])}。尚未执行。",
            f"全期有 {data['weakDays']} 个交易日的前一日为 U 低预算。下表弱市收益仅复合这些交易日。",
            "",
            "| 组合 | 全期年化 | 最大回撤 | 留出年化 | 弱市收益 |",
            "|---|---:|---:|---:|---:|",
        ]
        for key in ("T", "U", "TU", "QF", "CF", "VL"):
            row = d["stats"][key]
            out = test["metrics"][key]["annual"] if test else None
            lines.append(
                f"| {key} | {pct(row['annual'])} | {pct(row['drawdown'])} | {pct(out)} | {pct(data['weakReturns'][key])} |"
            )
    if d.get("defense"):
        books = d["defense"]["books"]
        z = books["W"]["latest"]
        lines += [
            "",
            "## 组合防御与动态仓位",
            "",
            f"{z['signal']} 收盘通过 {z['votes']} / 3 项条件。站上均线的比例为 {pct(z['breadth'])}，年化波动率 {pct(z['volatility'])}。新信号尚未执行。",
            "",
            "| 组合 | 全期年化 | 最大回撤 | 平均仓位 | 当前仓位 | 次日预算 | 计划动作 |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for k, label in zip("UVW", ["二档防御", "四档仓位", "回撤控制"]):
            row = d["stats"][k]
            v = books[k]["latest"]
            lines.append(
                f"| {k} {label} | {pct(row['annual'])} | {pct(row['drawdown'])} | {pct(books[k]['average'])} | {pct(v['before'])} | {pct(v['budget'])} | {v['action']} |"
            )
        lines += [
            "",
            f"W 组近 120 个净值点的回撤为 {pct(z['drawdown'])}。仓位上限不保证实际损失可控。",
        ]
    if d.get("outlook"):
        z = d["outlook"]["latest"]
        lines += [
            "",
            "## 行业景气、公司业绩预告与换手",
            "",
            f"{z['signal']} 有 {z['sectors']} 个可比行业，候选股中 {z['comparable']} / {z['candidates']} 只有可比预告。跨报告期增速变化仅作代理，缺失中性。",
            "",
            "| 组合 | 年化 | 最大回撤 | 留出年化 | 年化单边换手 |",
            "|---|---:|---:|---:|---:|",
        ]
        for k, label in zip("QRST", ["原组止损", "行业景气", "业绩预告", "持仓保留"]):
            row = d["stats"][k]
            out = test["metrics"][k]["annual"] if test else None
            turnover = row["turnover"] * 252 / section["full"]["days"]
            lines.append(
                f"| {k} {label} | {pct(row['annual'])} | {pct(row['drawdown'])} | {pct(out)} | {pct(turnover)} |"
            )
    if d.get("style"):
        st = d["style"]
        events = [e for e in st["events"] if e["book"] == "P"]
        latest = st["latest"]
        lines += [
            "",
            "## 市值风格与移动止损",
            "",
            f"最新风格为{latest['mode']}，市值截至 {latest['capDay']}，覆盖 {pct(latest['coverage'])}。"
            f"中证 500 相对沪深 300 的 20、60 日收益差分别为 {100*latest['short']:.2f} 和 {100*latest['long']:.2f} 个百分点。",
            "",
            "| 组合 | 年化 | 最大回撤 | 留出年化 |",
            "|---|---:|---:|---:|",
        ]
        for k, label in zip(
            "LNOPQ",
            ["融资增强", "小盘倾向", "风格切换", "移动止损", "L 加止损（探索）"],
        ):
            row = d["stats"][k]
            out = test["metrics"][k]["annual"] if test else None
            lines.append(
                f"| {k} {label} | {pct(row['annual'])} | {pct(row['drawdown'])} | {pct(out)} |"
            )
        lines += [
            "",
            f"P 组全期触发 {len(events)} 次止损，已卖出 {sum(e['status']=='已卖出' for e in events)} 次，"
            f"其中有延迟记录的触发共 {sum(e['delays']>0 for e in events)} 次。止损按次日或此后可卖日收盘模拟。",
        ]
    if d.get("quality"):
        q = d["quality"]["latest"]
        lines.extend(
            [
                "",
                "## 财报与融资验证",
                "",
                "K 加入成长和盈利质量，L 加入融资强度，M 按市场宽度调整持股数。"
                "财报至少滞后一年，融资数据只反映融资交易。",
                "",
                "| 组合 | 全期年化 | 最大回撤 | 留出年化 |",
                "|---|---:|---:|---:|",
            ]
        )
        for key in ("C", "K", "L", "M"):
            row = d["stats"][key]
            holdout = test["metrics"][key]["annual"] if test else None
            lines.append(
                f"| {key} | {pct(row['annual'])} | {pct(row['drawdown'])} | {pct(holdout)} |"
            )
        lines += [
            "",
            f"最新候选 {q['candidates']} 只，财务覆盖 {pct(q['financial'])}，融资覆盖 {pct(q['margin'])}。"
            f"融资截至 {q['flowDay']}。M 目标 {q['selected']} 只，目标仓位 {pct(q['target'])}，未实际执行。",
        ]
    if d.get("timeline"):
        hist = d["timeline"]
        lines.extend(
            [
                "",
                "## 历史名单与缺价",
                "",
                f"使用 {len(hist['snapshots'])} 份快照，最新名单从 {hist['snapshots'][-1]['start']} 启用。最低行业覆盖率 {pct(hist['coverage'])}。",
                f"期末缺价且未结算 {len(hist['unresolved'])} 只。冻结金额按前收估值。",
            ]
        )
        for name, stats in d["stats"].items():
            if stats["frozen"]:
                lines.append(
                    f"- {name} 组期末冻结占比 {pct(sum(stats['frozen'].values()))}。"
                )
    c = d["comparison"]
    if c:
        gap = c["H"]["total"] - c["E"]["total"]
        lines.extend(
            [
                "",
                f"自 {c['start']} 首次产生不同因子权重，共 {c['days']} 个收益日。H 相对 E 的累计收益差为 {gap*100:+.2f} 个百分点。",
            ]
        )
    else:
        lines.extend(["", "H 尚未产生不同因子权重，暂无独立比较区间。"])
    lines.extend(
        [
            "",
            "## 持仓与调仓",
            "",
            f"对照来源为{source}。目标为当天 E 组信号，未实际执行。",
            "",
        ]
    )
    for title, key in ((source, "before"), ("目标组合", "after")):
        v = d[key]
        score = "样本不足" if v["health"] is None else f"{v['health']} / 100"
        breached = "、".join(k for k, passed in v["checks"].items() if passed is False)
        lines.append(
            f"- {title}共 {v['count']} 只，检查得分 {score}，最大行业占比 {pct(v['sector'])}，近 60 日固定权重年化波动 {pct(v['vol'])}。"
            + (f"需关注{breached}。" if breached else "")
        )
        if v["rows"] and v["rows"][0]["risk"] is not None:
            top = v["rows"][0]
            lines.append(
                f"  方差贡献最高的是 {plain(top['code'])}，贡献 {pct(top['risk'])}。"
            )
    orders = d["orders"]
    lines.extend(
        [
            "",
            f"按收盘价估算，拟增持 {sum(q>0 for _,q,_ in orders)} 只，减持 {sum(q<0 for _,q,_ in orders)} 只，费用合计 {sum(f for _,_,f in orders):,.2f} 元。未计次日限价和现金约束。",
            "",
            "## 行业与因子",
            "",
        ]
    )
    for v in d["rotation"][:3]:
        lines.append(
            f"- {plain(v['industry'])} 近 20 日 {pct(v['recent'])}，相对基准 {100*v['excess']:+.2f} 个百分点。"
        )
    if not d["rotation"]:
        lines.append("行业样本覆盖不足。")
    composite = d["factors"][-1]
    lines.extend(
        [
            "",
            f"Alpha 综合评分共有 {composite['n']} 个有效观察期。"
            + (
                f"平均 Rank IC 为 {composite['mean']:.3f}，正值比例 {pct(composite['positive'])}。"
                if composite["n"]
                else "没有足够的已完成样本。"
            ),
            "",
            "## E 组入选依据",
            "",
            "| 代码 | 分组 | 行业 | 目标 | 组内评分 | 主要依据 |",
            "|---|---|---|---:|---:|---|",
        ]
    )
    for row, reason in zip(d["picks"], d["explanations"]):
        side = "Alpha" if row["side"] == "Alpha" else "核心"
        lines.append(
            f"| {plain(row['code'])} | {side} | {plain(row['industry'])} | {pct(row['weight'])} | {reason['score']*100:.1f} | {plain(reason['reason'])} |"
        )
    return "\n".join(lines) + "\n"
