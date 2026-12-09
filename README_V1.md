# AlphaForge V1.0 冻结版 — 启动 / 停止 / 恢复 / 故障处理

> 本文件对应任务书 §五.9（启停说明）与 §六.14（启停/恢复/紧急停机）。
> **本版本尚未取得用户授权，不允许擅自开始 30 天模拟。** 启动前必须先读完
> `audit/phase6_v1/startup_checklist.md` 的 15 项检查并取得书面结论。

## 0. 版本定位（一句话）

全 A 股**线性 IC 加权**选股（唯一主策略，无 ML、无等权回退），
每 20 个交易日调仓一次，单票 ≤5%、单行业 ≤20%，初始资金 **100 万元**模拟盘，
行情/成交/成本/风控全部本地模拟，**不接任何券商、不发任何真实订单**。

## 1. 目录结构

```
quant_v1/
├── v1_daily.py        # 每日单次驱动（唯一入口）：自检→取数→选股→调仓→核对→日报
├── config.yaml        # 运行配置（必须与 v1_config.yaml 逐字节一致）
├── v1_config.yaml     # 冻结配置副本（md5 漂移检测基准）
├── fetch.py           # 行情/日线增量更新（--incremental）
├── run_all.py         # 因子计算 + 选股（引擎硬钉 linear，因子按冻结清单）
├── sim.py             # 模拟账户/订单/成交/成本/风控闸门/状态持久化
├── quotes.py          # Sina 行情接口 + 新鲜度检测
├── schedule.py        # 交易日判断/操作日程提醒（只读，不触发交易）
├── backtest*.py       # 历史回测（仅参考，不参与实盘信号）
├── factors.py         # 36 个 PIT_SAFE 因子库
├── risk_weights.py    # 组合权重约束（迭代 cap + 再分配）
├── data/              # 日线/股票池/行业/停牌信息（从 quant_fixed 复制）
├── state/             # 模拟账户状态（account.json / trades.csv / nav.csv）
├── output/            # 清单 picks.csv / summary.json / daily_reports/
├── logs/              # events.log / v1_daily.log
├── tests/             # 冻结版专项测试（34 项，失败即阻断）
└── _origin/           # 修复前原始文件 + md5（回滚对照）
```

状态/日志/成交全部落在本目录内，**与 `quant/` 完全隔离**，不影响既有模拟账户与在跑任务。

## 2. 首次启动

```bash
cd quant_v1
python v1_daily.py --init-account     # 初始化 100 万模拟账户（state/account.json）
python v1_daily.py --dry-run          # 全流程演练：跑自检/取数/选股，不成交
```

`--init-account` 幂等（reset=True 覆盖）；账户不存在时主流程也会自动按 100 万初始化。
**首次务必先 `--dry-run` 跑通一次**，确认日报、清单、日志三类产物齐全，再进入真实模拟节奏。

## 3. 每日运行（30 天节奏）

单次执行、不常驻，一个交易日收盘后跑一次（约 2–3 分钟）：

```bash
cd quant_v1
python v1_daily.py                    # 完整流程
python v1_daily.py --skip-fetch       # 数据已是最新时跳过取数
python v1_daily.py --status           # 只看账户/净值/核对/风控告警
```

**建议调度**（Windows 计划任务，每个交易日 15:10 执行一次；示例，需用户自行创建/审核）：

```
schtasks /Create /TN "AlphaForgeV1_Daily" /TR "C:\...\python.exe C:\...\quant_v1\v1_daily.py" /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 15:10
```

是否交易日由 `schedule.trading_today()` 用实时行情日期判断（不依赖硬编码节假日表）；
休市日驱动会自动空转退出，不会产生订单。

## 4. 停止

| 场景 | 操作 | 效果 |
|---|---|---|
| 单次中断 | Ctrl+C / 结束进程 | 本次流程终止；已成交订单与状态已落盘，不会丢 |
| 暂停模拟 | 删除/禁用计划任务，不再执行 `v1_daily.py` | 无新订单，账户冻结在当前状态 |
| 永久停止 | 停任务 + `git checkout`/从 `_origin` 回滚代码（见 rollback_plan） | 完全回到冻结前状态 |

驱动本身**不常驻、不监听端口**，停止 = 不再运行下一次；无需"关闭服务"。

## 5. 恢复（异常后接着跑）

1. **进程被杀/断电**：状态在 `state/account.json`（原子写：先 `.tmp` 再替换），
   重启后 `sim.load()` 自动续上；当日未完成的步骤重跑一次即可。
2. **同一天重复执行**：订单幂等登记簿 `state/account.json: order_ids`
   （`信号日期|代码|方向|股数`）保证同一信号不二次成交，重跑安全。
3. **取数失败**：当天 `--skip-fetch` 重跑选股部分；数据不新鲜时 `quotes.freshness_check`
   会拦在自检，不会带病下单。
4. **调仓被拒**（停牌/涨跌停/非交易窗口）：拒单明细进 `logs/events.log` 与日报，
   继续持有该股，下个调仓日再处理；**不影响其他订单**。

## 6. 故障处理表（按启动自检/运行期分类）

| 现象 | 处置 |
|---|---|
| 自检 FAIL「config.yaml 与冻结副本不一致」 | 配置被改动 → 对照 `v1_config.yaml` 恢复或重新走冻结评审，**禁止带病启动** |
| 自检 FAIL「行情延迟 >20 分钟 / 无返回 / 无法解析」 | 接口断流或限流 → 当天跳过（`--skip-fetch` 无意义，应直接不跑），查网络/Sina 限流 |
| 自检 FAIL「疑似真实交易关键字」 | 代码被注入券商 SDK/Token → 立即停止，按 `_origin` 对照排查 |
| 自检 FAIL「account.json 损坏/缺字段」 | 从 `state/` 下最近备份或 `--init-account` 重开（**旧账户不可恢复时记录为事故**） |
| 选股失败 / picks.csv 为空 | 因子或数据异常 → `emergency_stop`，**禁止等权回退**，人工查 `output/` 日志 |
| 核对 FAIL「现金+市值≠总资产」 | 账实不符 → 停止后续运行，保留现场，按 `audit/phase6_v1/rollback_plan.md` 处理 |
| 风控告警（单日 ≤-3% / 回撤 ≤-15%） | 只告警不自动平仓；出现在日报 `alerts`，人工决定是否暂停 |

## 7. 紧急停机（§九）

满足任一紧急停止条件时（资金核对失败、picks 为空、自检 FAIL、行情长期过期、
或人工判断必须停）：

1. **不再执行下一次 `v1_daily.py`**（停计划任务/不手动跑）——这是唯一生效的停机动作；
2. 代码侧 `emergency_stop(reason)` 会向 `logs/events.log` 写 `ERROR` 级记录并停新订单；
3. **保留全部现场**：`state/`、`output/`、`logs/`、`data/` 一律不得删改，供复盘取证。

## 8. 硬边界（任何情况下不得越过）

1. 不接券商、不充钱、不发真实订单（启动自检强制扫描券商关键字）；
2. 主策略恒为线性 IC：`--engine` 只接受 `linear`，非 linear 直接 `SystemExit`；
3. 因子只用 `v1.factors_frozen` 的 36 个 PIT_SAFE 因子，财务因子（ep/bp/size）永久排除；
4. 初始资金 100 万元；改 `config.yaml` 任何字段都会触发 md5 漂移 FAIL；
5. `quant/` 目录保持只读，V1.0 的一切不写回 `quant/`。

## 9. 日常观测

- 账户：`python v1_daily.py --status`
- 日报：`output/daily_reports/daily_<日期>.md`（清单/调仓/持仓/告警）
- 流水：`state/trades.csv`（含订单号）、`state/nav.csv`（净值曲线）
- 事件：`logs/events.log`、`logs/v1_daily.log`
