# AlphaForge V1.0

面向 A 股的多因子选股与模拟交易系统。通过线性 IC 加权生成选股信号，在本地模拟成交、交易成本和账户盈亏。项目不连接券商，仅供研究。

| 初始模拟资金 | 调仓周期 | 单股权重上限 | 单行业权重上限 |
| --- | --- | --- | --- |
| 100 万元 | 20 个交易日 | 5% | 20% |

## 在本地验证

以下步骤使用 Python 3.12。在仓库根目录创建虚拟环境。

```bash
python -m venv .venv
source .venv/bin/activate
```

Windows PowerShell 请将第二行替换为 `.\.venv\Scripts\Activate.ps1`。激活后执行以下命令。

```bash
python -m pip install -r requirements.txt
python tests/test_v1_fixes.py
python tests/test_sim_pnl_v1.py
```

两个脚本可以离线运行，无需下载行情或初始化账户。第一组检查停牌、涨跌停、报价时效和组合约束等规则，第二组检查盈亏、T+1 限制及交易台账。第一组的详细结果保存在 `logs/test_v1_fixes.json`。

## 从哪里读代码

- [因子计算](factors.py) → [选股](run_all.py) → [权重约束](risk_weights.py)
- [行情处理](quotes.py) → [模拟成交与估值](sim.py) → [每日流程](v1_daily.py)

## 数据与启动限制

公开仓库仅附带数据元信息，未包含本地行情缓存。`fetch.py` 用于联网获取行情，单独运行行业数据脚本 `fetch_industry.py` 还需安装 `akshare`。请只加载可信来源的 pickle 文件。

[冻结版操作手册](README_V1.md) 中的 `quant_v1/` 指项目根目录。手册要求的启动检查清单未随公开仓库提供。离线测试通过不代表已满足启动条件，请勿据此启动 30 天模拟。
